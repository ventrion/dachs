The page of [Dachs](https://github.com/ventrion/dachs). Open `index.html`; there is nothing to build.

The fonts are iA Writer Quattro and Mono, under the SIL Open Font License (`fonts/OFL.txt`).

`agents.md` is a copy of the guide for coding agents, which is written in the main branch, in
`skills/dachs-go-agents/references/guide.md`. `llms.txt` is the overview for language models.
After a release, here with v0.2.0:

    git show v0.2.0:skills/dachs-go-agents/references/guide.md > agents.md
    sed -i 's/0\.1\.2/0.2.0/g' llms.txt index.html
    go run check/main.go

The last command compiles and tests the code of the guide with that version, and finds forgotten
versions and dead links. GitHub runs it for every push here, and after every release.
