// Package awsauth finds AWS credentials and signs requests with them, as far
// as a client of a few AWS services needs it.
//
//	chain := &awsauth.Chain{Profile: "work"}
//	creds, err := chain.Credentials(ctx)
//	region, err := chain.Region()
//	awsauth.Sign(r, body, creds, region, "bedrock", time.Now())
//
// The sources are those of the AWS SDKs, in the same order: the environment,
// a web identity token (EKS), the shared configuration files with keys, roles,
// SSO sessions and credential processes, the credentials endpoint of a
// container (ECS, EKS Pod Identity), and the metadata of an EC2 instance.
package awsauth

import (
	"cmp"
	"context"
	"errors"
	"fmt"
	"net/http"
	"os"
	"strings"
	"sync"
	"time"
)

// refreshBefore is how long before they expire credentials are replaced.
const refreshBefore = 5 * time.Minute

// ErrNoCredentials is returned if none of the sources has any credentials.
var ErrNoCredentials = errors.New("no AWS credentials found: set AWS_ACCESS_KEY_ID and AWS_SECRET_ACCESS_KEY, or configure a profile")

// Chain finds credentials and keeps them until they are about to expire. The
// zero value searches the usual places. A Chain is safe for concurrent use.
type Chain struct {
	// Static credentials are used as they are if they are set.
	Static Credentials
	// Profile names a profile of the shared configuration. It takes precedence
	// over the environment, which the default does not: that is AWS_PROFILE, or
	// "default".
	Profile string
	// HTTP is used to reach STS and SSO.
	HTTP *http.Client

	mu      sync.Mutex
	cached  Credentials
	loading *search // the one under way
}

type search struct {
	done chan struct{} // closed at the end
	err  error         // unless it failed because its caller gave up
}

// Credentials returns valid credentials. Concurrent callers share one search
// and its error.
func (c *Chain) Credentials(ctx context.Context) (Credentials, error) {
	if c.Static.AccessKeyID != "" {
		return c.Static, nil
	}
	for {
		c.mu.Lock()
		have, loading := c.cached, c.loading
		left := time.Until(have.Expires)
		usable := have.AccessKeyID != "" && (have.Expires.IsZero() || left > 10*time.Second)
		if usable && (have.Expires.IsZero() || left > refreshBefore || loading != nil) {
			c.mu.Unlock()
			return have, nil
		}
		if loading == nil {
			s := &search{done: make(chan struct{})}
			c.loading = s
			c.mu.Unlock()
			fresh, err := c.load(ctx)
			c.mu.Lock()
			if err == nil {
				c.cached = fresh
			} else if ctx.Err() == nil {
				s.err = err
			}
			c.loading = nil
			c.mu.Unlock()
			close(s.done)
			if err != nil && usable && ctx.Err() == nil {
				return have, nil // the next request tries again
			}
			return fresh, err
		}
		c.mu.Unlock()
		select {
		case <-loading.done:
			if loading.err != nil {
				return Credentials{}, loading.err
			}
		case <-ctx.Done():
			return Credentials{}, context.Cause(ctx)
		}
	}
}

func (c *Chain) load(ctx context.Context) (Credentials, error) {
	if c.Profile == "" {
		if creds := environment(); creds.AccessKeyID != "" {
			return creds, nil
		}
		if file := os.Getenv("AWS_WEB_IDENTITY_TOKEN_FILE"); file != "" {
			region, _ := c.Region()
			return c.webIdentity(ctx, role{ARN: os.Getenv("AWS_ROLE_ARN"), Session: os.Getenv("AWS_ROLE_SESSION_NAME"), Region: region}, file)
		}
	}
	files, name, err := c.config()
	if err != nil {
		return Credentials{}, err
	}
	creds, err := c.fromProfile(ctx, files, name, nil)
	if err != ErrNoCredentials { // also if it wraps that: a broken profile must not be passed over
		return creds, err
	}
	if os.Getenv("AWS_CONTAINER_CREDENTIALS_RELATIVE_URI") != "" || os.Getenv("AWS_CONTAINER_CREDENTIALS_FULL_URI") != "" {
		return container(ctx)
	}
	return instance(ctx)
}

// environment returns the credentials in environment variables, if there are any.
func environment() Credentials {
	id, secret := os.Getenv("AWS_ACCESS_KEY_ID"), os.Getenv("AWS_SECRET_ACCESS_KEY")
	if id == "" || secret == "" {
		return Credentials{}
	}
	return Credentials{AccessKeyID: id, SecretAccessKey: secret, SessionToken: os.Getenv("AWS_SESSION_TOKEN")}
}

// Region returns the region set in the environment or the profile.
func (c *Chain) Region() (string, error) {
	files, name, err := c.config()
	if err != nil {
		return "", err
	}
	region := cmp.Or(os.Getenv("AWS_REGION"), os.Getenv("AWS_DEFAULT_REGION"), files.profiles[name]["region"])
	if region == "" {
		return "", fmt.Errorf("no AWS region: set AWS_REGION, or region in the profile %q", name)
	}
	return region, nil
}

// config reads the shared configuration and says which profile to use.
func (c *Chain) config() (config, string, error) {
	files, err := readConfig()
	if err != nil {
		return files, "", err
	}
	name := cmp.Or(c.Profile, os.Getenv("AWS_PROFILE"), os.Getenv("AWS_DEFAULT_PROFILE"))
	if name != "" && files.profiles[name] == nil {
		return files, "", fmt.Errorf("the AWS profile %q does not exist", name)
	}
	return files, cmp.Or(name, "default"), nil
}

// Endpoint returns the URL of a service in a region, without a trailing
// slash. Service is the start of its host name, such as "sts". As in the AWS
// SDKs, a variable such as AWS_ENDPOINT_URL_STS replaces the URL.
func Endpoint(service, region string) string {
	id := cmp.Or(map[string]string{"portal.sso": "SSO", "oidc": "SSO_OIDC"}[service], strings.ToUpper(strings.ReplaceAll(service, "-", "_")))
	if u := cmp.Or(os.Getenv("AWS_ENDPOINT_URL_"+id), os.Getenv("AWS_ENDPOINT_URL")); u != "" {
		return strings.TrimSuffix(u, "/")
	}
	domain := "amazonaws.com"
	for _, partition := range []struct{ prefix, domain string }{
		{"cn-", "amazonaws.com.cn"}, {"eusc-", "amazonaws.eu"}, {"us-iso-", "c2s.ic.gov"}, {"us-isob-", "sc2s.sgov.gov"},
		{"eu-isoe-", "cloud.adc-e.uk"}, {"us-isof-", "csp.hci.ic.gov"},
	} {
		if strings.HasPrefix(region, partition.prefix) {
			domain = partition.domain
		}
	}
	return "https://" + service + "." + region + "." + domain
}
