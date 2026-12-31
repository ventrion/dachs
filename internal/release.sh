#!/bin/sh
# Makes a release: internal/release.sh v0.2.0
#
# It sets the version in the modules and the guide for coding agents, commits that, tries the result like
# somebody who has never seen this repository, and makes the tags. All of that
# happens on this machine; what to push is printed at the end. Further arguments
# go to git commit, for example -S.
set -eu

v=${1:?which version, such as v0.2.0?}
shift
root=github.com/ventrion/dachs
libs="durable/dbos durable/temporal kit/codemode mcp otel realtime yaml"

cd "$(dirname "$0")/.."
if [ -n "$(git status --porcelain)" ]; then
	echo "There are changes that are not committed." >&2
	exit 1
fi
if [ -n "$(git tag -l "$v" "*/$v")" ]; then
	echo "$v exists. Take the next version: what is public cannot be changed." >&2
	exit 1
fi

tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT

# Go gets the modules of this repository from a copy, and has its own cache, so
# that nothing remembers a version that is not public yet.
GOPROXY="file://$(go env GOMODCACHE)/cache/download,$(go env GOPROXY)"
export GOPROXY GOPRIVATE=$root GOWORK=off GOFLAGS=-modcacherw
export GIT_CONFIG_COUNT=1 GIT_CONFIG_KEY_0="url.$tmp/repo.insteadOf" GIT_CONFIG_VALUE_0="https://$root"

publish() { # makes the copy, with its tags, and forgets what was there before
	rm -rf "$tmp/repo" "$tmp/mod"
	export GOMODCACHE="$tmp/mod"
	git clone -q --bare . "$tmp/repo"
	for t in "$v" $(for m in $libs cmd/dachs; do echo "$m/$v"; done); do
		git -C "$tmp/repo" tag "$t"
	done
}

for m in $libs; do
	go -C "$m" mod edit -require="$root@$v"
done
go -C cmd/dachs mod edit -require="$root@$v" -require="$root/kit/codemode@$v" -require="$root/mcp@$v" -require="$root/yaml@$v"
guide=skills/dachs-go-agents/references/guide.md # names one version, a test sees to that
sed -i "s/v[0-9][0-9]*\\.[0-9][0-9]*\\.[0-9][0-9]*/$v/g" $guide
git commit -q -a -m "Release $v" "$@"

publish # for the checksums in cmd/dachs/go.sum, which do not depend on that file
go -C cmd/dachs mod tidy
git commit -q -a --amend --no-edit "$@"

echo "Trying it"
publish
mkdir "$tmp/user"
(
	cd "$tmp/user"
	go mod init example.test/user 2>/dev/null
	go get "$root@$v" $(for m in $libs; do echo "$root/$m@$v"; done) 2>/dev/null
	go build -p 3 "$root/..." $(for m in $libs; do echo "$root/$m/..."; done)
	GOBIN="$tmp/bin" go install "$root/cmd/dachs@$v"
	go version -m "$tmp/bin/dachs" | grep "$root"
	go list -m -f '{{.Path}} {{.Version}}' all | grep "^$root"
)

git tag -a -m "Dachs $v" "$v"
for m in $libs cmd/dachs; do
	git tag -a -m "Dachs $v: $m" "$m/$v"
done
echo "Good. To publish it:"
echo "git push --atomic origin HEAD $(git tag -l "$v" "*/$v" | tr '\n' ' ')"
