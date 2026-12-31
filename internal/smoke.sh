#!/bin/sh
# Tries a published version like somebody who has never seen this repository:
# internal/smoke.sh v0.2.0 [module...]
#
# Unlike release.sh, which tries a version before anybody can see it, this one
# gets everything from Go's public proxy, with an empty cache and checksums
# verified. It changes nothing. Without modules, such as mcp, or . for the core,
# it tries all of them.
set -eu

v=${1:?which version, such as v0.2.0?}
shift
root=github.com/ventrion/dachs
[ $# -gt 0 ] || set -- . durable/dbos durable/temporal kit/codemode mcp otel realtime yaml cmd/dachs

tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
export GOPROXY=https://proxy.golang.org GOSUMDB=sum.golang.org GOPRIVATE= GONOSUMDB= GONOPROXY= GOINSECURE=
export GOWORK=off GOFLAGS=-modcacherw GOMODCACHE="$tmp/mod"

install_command() {
	GOBIN="$tmp/bin" go install "$root/cmd/dachs@$v"
	go version -m "$tmp/bin/dachs" | grep -q "mod.*$root/cmd/dachs.*$v"
	echo "ok $root/cmd/dachs $v"
}

# Every module on its own, so that none needs what another one brings along.
for m; do
	if [ "$m" = cmd/dachs ]; then
		install_command
		continue
	fi
	path=$root
	[ "$m" = . ] || path=$root/$m
	mkdir -p "$tmp/user/$m"
	cd "$tmp/user/$m"
	go mod init example.test/user 2>/dev/null
	go get "$path@$v"
	go build -p 3 "$path/..."
	got=$(go list -m -f '{{.Version}}{{with .Replace}} replaced{{end}}' "$path")
	core=$(go list -m -f '{{.Version}}' $root)
	if [ "$got" != "$v" ] || [ "$core" != "$v" ]; then
		echo "$path: $got with core $core" >&2
		exit 1
	fi
	echo "ok $path $got"
done
