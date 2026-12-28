package anthropic

import (
	"cmp"
	"context"
	"errors"
	"net/url"
	"os"

	"github.com/ventrion/dachs/internal/gcpauth"
	"github.com/ventrion/dachs/native"
)

const (
	vertexProvider  = "anthropic-vertex"
	foundryProvider = "anthropic-foundry"
)

var errNoAddress = errors.New("the address of the Foundry resource is missing; set ANTHROPIC_FOUNDRY_RESOURCE")

// Vertex returns a client for Claude on Vertex AI, which is operated by Google.
// The project defaults to GOOGLE_CLOUD_PROJECT, or else to the one of the
// credentials. The location is a region such as "europe-west1", a multi-region
// ("us" or "eu") or "global"; it defaults to GOOGLE_CLOUD_LOCATION, then to
// "global".
//
// The client uses the application default credentials of the machine unless
// Authorize is replaced. Files at URLs are downloaded first. Uploaded files,
// batches and most native tools are not available.
func Vertex(project, location string) Client {
	location = cmp.Or(location, os.Getenv("GOOGLE_CLOUD_LOCATION"), "global")
	host := location + "-aiplatform.googleapis.com"
	switch location {
	case "global":
		host = "aiplatform.googleapis.com"
	case "us", "eu":
		host = "aiplatform." + location + ".rep.googleapis.com"
	}
	credentials := &gcpauth.Credentials{}
	c := Client{Provider: vertexProvider, BaseURL: "https://" + host, Authorize: credentials.Authorize}
	c.platform = platform{
		lacks:    []string{native.KindWebFetch, native.KindCodeExecution, native.KindMCP, native.KindAdvisor},
		basicWeb: true, noFiles: true, cloud: true,
	}
	c.platform.route = func(ctx context.Context, endpoint string, body map[string]any) (string, error) {
		id := cmp.Or(project, os.Getenv("GOOGLE_CLOUD_PROJECT"))
		if id == "" {
			var err error
			if id, err = credentials.Project(ctx); err != nil {
				return "", err
			}
			if id == "" {
				return "", errors.New("the credentials do not name a project; set GOOGLE_CLOUD_PROJECT")
			}
		}
		body["anthropic_version"] = "vertex-2023-10-16"
		path := "/v1/projects/" + url.PathEscape(id) + "/locations/" + url.PathEscape(location) + "/publishers/anthropic/models/"
		if endpoint == countEndpoint {
			return path + "count-tokens:rawPredict", nil
		}
		name, _ := body["model"].(string)
		delete(body, "model")
		if body["stream"] == true {
			return path + url.PathEscape(name) + ":streamRawPredict", nil
		}
		return path + url.PathEscape(name) + ":rawPredict", nil
	}
	return c
}

// Foundry returns a client for Claude in Microsoft Foundry. The resource is the
// name of the Foundry resource. It defaults to ANTHROPIC_FOUNDRY_BASE_URL, which
// is a complete address, then to ANTHROPIC_FOUNDRY_RESOURCE. The key is taken
// from ANTHROPIC_FOUNDRY_API_KEY unless it is set. To use a token of
// Microsoft Entra ID, replace Authorize.
//
// Models are the names of deployments; see [Client.Models] if they are not
// those of the models. Batches and the advisor are not available. Code
// execution, uploaded files and remote MCP servers work only with deployments
// that Anthropic hosts.
func Foundry(resource string) Client {
	c := Client{Provider: foundryProvider}
	c.platform = platform{key: "ANTHROPIC_FOUNDRY_API_KEY", lacks: []string{native.KindAdvisor}, basicWeb: true, cloud: true}
	if resource == "" {
		c.BaseURL = os.Getenv("ANTHROPIC_FOUNDRY_BASE_URL")
		resource = os.Getenv("ANTHROPIC_FOUNDRY_RESOURCE")
	}
	if c.BaseURL == "" && resource != "" {
		c.BaseURL = "https://" + resource + ".services.ai.azure.com/anthropic"
	}
	return c
}
