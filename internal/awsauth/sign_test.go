package awsauth

import (
	"net/http"
	"strings"
	"testing"
	"time"
)

func TestSign(t *testing.T) {
	suite := Credentials{AccessKeyID: "AKIDEXAMPLE", SecretAccessKey: "wJalrXUtnFEMI/K7MDENG+bPxRfiCYEXAMPLEKEY"}
	withToken := suite
	withToken.SessionToken = "6e86291e8372ff2a2260956d9b8aae1d763fbf315fa00fa31553b73ebf194267"
	s3 := Credentials{AccessKeyID: "AKIAIOSFODNN7EXAMPLE", SecretAccessKey: "wJalrXUtnFEMI/K7MDENG/bPxRfiCYEXAMPLEKEY"}
	suiteTime := time.Date(2015, 8, 30, 12, 36, 0, 0, time.UTC)
	sdk := Credentials{AccessKeyID: "AKID", SecretAccessKey: "SECRET", SessionToken: "SESSION"}

	for _, test := range []struct {
		name, method, url, contentType, body string
		creds                                Credentials
		region, service                      string
		at                                   time.Time
		signed, signature                    string
	}{
		// From the AWS signing test suite (awslabs/aws-c-auth, tests/aws-signing-test-suite/v4).
		{"get-vanilla", "GET", "https://example.amazonaws.com/", "", "", suite, "us-east-1", "service", suiteTime,
			"host;x-amz-date", "5fa00fa31553b73ebf1942676e86291e8372ff2a2260956d9b8aae1d763fbf31"},
		{"get-vanilla-query-order-encoded", "GET", "https://example.amazonaws.com/?Param-3=Value3&Param=Value2&%E1%88%B4=Value1", "", "", suite, "us-east-1", "service", suiteTime,
			"host;x-amz-date", "371d3713e185cc334048618a97f809c9ffe339c62934c032af5a0e595648fcac"},
		{"get-vanilla-with-session-token", "GET", "https://example.amazonaws.com/", "", "", withToken, "us-east-1", "service", suiteTime,
			"host;x-amz-date;x-amz-security-token", "07ec1639c89043aa0e3e2de82b96708f198cceab042d4a97044c66dd9f74e7f8"},
		// From the first version of that suite, before it signed Content-Length.
		{"post-x-www-form-urlencoded", "POST", "https://example.amazonaws.com/", "application/x-www-form-urlencoded", "Param1=value1", suite, "us-east-1", "service", suiteTime,
			"content-type;host;x-amz-date", "ff11897932ad3f4e8b18135d722051e5ac45fc38421b1da7b9d196a0fe09473a"},
		// From the AWS SDK for Go v2 (aws/signer/v4, TestStandaloneSign). Its path
		// needs an escape, which is escaped again for the signature.
		{"escaped path", "GET", "https://hostname-clusterkey.us-west-2.es.amazonaws.com/logs-%2A/_search?pretty=true", "", "", sdk, "us-west-2", "es", time.Unix(0, 0),
			"host;x-amz-date;x-amz-security-token", "79d0760751907af16f64a537c1242416dacf51204a7dd5284492d15577973b91"},
		// Made with curl 8.23 and its option --aws-sigv4 aws:amz:us-east-1:bedrock.
		{"model named by its ARN", "POST", "http://bedrock-runtime.us-east-1.amazonaws.com/model/arn%3Aaws%3Abedrock%3Aus-east-1%3A123456789012%3Ainference-profile%2Fus.amazon.nova-lite-v1%3A0/converse",
			"application/json", `{"messages":[]}`, Credentials{AccessKeyID: "AKID", SecretAccessKey: "SECRET"}, "us-east-1", "bedrock", time.Date(2026, 12, 28, 17, 19, 58, 0, time.UTC),
			"content-type;host;x-amz-date", "55e644037e841842de232b392f652e7e6d989272e07dd1a04f1c0ab621eea13f"},
		// From the documentation of S3 (Signature Calculations for the Authorization Header).
		{"S3 list", "GET", "https://examplebucket.s3.amazonaws.com/?max-keys=2&prefix=J", "", "", s3, "us-east-1", "s3", time.Date(2013, 5, 24, 0, 0, 0, 0, time.UTC),
			"host;x-amz-content-sha256;x-amz-date", "34b48302e7b5fa45bde8084f4b7868a86f0a534bc59db6670ed5711ef69dc6f7"},
		// Made with curl 8.23 and its option --aws-sigv4 aws:amz:eu-west-1:s3.
		{"S3 key", "PUT", "http://127.0.0.1:18765/bucket/a%20b/%C3%A4%2B%25/x%3Dy", "application/octet-stream", "hello", Credentials{AccessKeyID: "AKID", SecretAccessKey: "SECRET"}, "eu-west-1", "s3", time.Date(2026, 12, 28, 18, 43, 7, 0, time.UTC),
			"content-type;host;x-amz-content-sha256;x-amz-date", "339e147800ee28d78fbcab5ec0d6846be1330733d8882d0d9b413b99452b05d0"},
		{"S3 lifecycle", "GET", "https://examplebucket.s3.amazonaws.com/?lifecycle", "", "", s3, "us-east-1", "s3", time.Date(2013, 5, 24, 0, 0, 0, 0, time.UTC),
			"host;x-amz-content-sha256;x-amz-date", "fea454ca298b7da1c68078a5d1bdbfbbe0d65c699e0f91ac7a200a0136783543"},
	} {
		t.Run(test.name, func(t *testing.T) {
			r, err := http.NewRequest(test.method, test.url, strings.NewReader(test.body))
			if err != nil {
				t.Fatal(err)
			}
			if test.contentType != "" {
				r.Header.Set("Content-Type", test.contentType)
			}
			Sign(r, []byte(test.body), test.creds, test.region, test.service, test.at)
			want := "AWS4-HMAC-SHA256 Credential=" + test.creds.AccessKeyID + "/" + test.at.UTC().Format("20060102") + "/" + test.region + "/" + test.service +
				"/aws4_request, SignedHeaders=" + test.signed + ", Signature=" + test.signature
			if got := r.Header.Get("Authorization"); got != want {
				t.Errorf("got  %s\nwant %s", got, want)
			}
		})
	}
}

func TestEscape(t *testing.T) {
	if got := escape("a b/c~é*%2F", ""); got != "a%20b%2Fc~%C3%A9%2A%252F" {
		t.Error(got)
	}
}
