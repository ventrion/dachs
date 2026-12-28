module github.com/ventrion/dachs/cmd/dachs

go 1.27

require (
	github.com/ventrion/dachs v0.0.0
	github.com/ventrion/dachs/kit/codemode v0.0.0
	github.com/ventrion/dachs/mcp v0.0.0
	github.com/ventrion/dachs/yaml v0.0.0
	golang.org/x/term v0.49.0
)

require (
	github.com/google/jsonschema-go v0.4.3 // indirect
	github.com/modelcontextprotocol/go-sdk v1.9.1 // indirect
	github.com/segmentio/asm v1.1.3 // indirect
	github.com/segmentio/encoding v0.5.4 // indirect
	github.com/yosida95/uritemplate/v3 v3.0.2 // indirect
	go.starlark.net v0.0.0-20261221180255-43101ead1d42 // indirect
	go.yaml.in/yaml/v3 v3.0.6 // indirect
	golang.org/x/oauth2 v0.35.0 // indirect
	golang.org/x/sync v0.20.0 // indirect
	golang.org/x/sys v0.51.0 // indirect
	golang.org/x/time v0.15.0 // indirect
)

replace (
	github.com/ventrion/dachs => ../..
	github.com/ventrion/dachs/kit/codemode => ../../kit/codemode
	github.com/ventrion/dachs/mcp => ../../mcp
	github.com/ventrion/dachs/yaml => ../../yaml
)
