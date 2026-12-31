# Working on Dachs

This is for work on this repository. To write programs that use Dachs, read
https://dachs.ventrion.dev/agents.md instead.

- [docs/CONTRIBUTING.md](docs/CONTRIBUTING.md) has the rules and a map of the packages.
  Read it before changing anything.
- [docs/DESIGN.md](docs/DESIGN.md) says why things are as they are.
- [docs/PARITY.md](docs/PARITY.md) says what exists, what is missing, and how it was tested.
  Keep it true when you change that.
- The core module has no dependencies outside the standard library. Keep it that way.
- Tests need no network and no keys. `internal/live` is the exception, and runs by hand only.
