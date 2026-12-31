The page of [Dachs](https://github.com/ventrion/dachs). Open `index.html`; there is nothing to build.

The fonts are iA Writer Quattro and Mono, under the SIL Open Font License (`fonts/OFL.txt`).

`agents.md` is the guide for coding agents, `llms.txt` the overview for language models. After a release, set
the new version in both and in `index.html`, and run

    go run check/main.go

It compiles and tests the code of the guide with that version, and finds forgotten versions and dead links.
GitHub runs it for every push here, and after every release.
