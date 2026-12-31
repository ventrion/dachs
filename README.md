The page of [Dachs](https://github.com/ventrion/dachs). Open `index.html`; there is nothing to build.

The fonts are iA Writer Quattro and Mono, under the SIL Open Font License (`fonts/OFL.txt`).

`agents.md` is a copy of the guide for coding agents, which is written in the main branch, in
`skills/dachs-go-agents/references/guide.md`. `llms.txt` is the overview for language models.
After a release, here with v0.2.0:

    git show v0.2.0:skills/dachs-go-agents/references/guide.md > agents.md
    sed -i 's/0\.1\.2/0.2.0/g' llms.txt index.html
    sed -i "s|<lastmod>.*</lastmod>|<lastmod>$(date -u +%F)</lastmod>|" sitemap.xml
    go run check/main.go

The last command compiles and tests the code of the guide with that version, and finds forgotten
versions, dead links and old dates in the sitemap. GitHub runs it for every push here, and after every release.

After a push, `announce/main.go` waits until the changed pages are online and tells Bing and other
search engines about them with [IndexNow](https://www.indexnow.org). The file with the long name is
the key for that. It is public on purpose: it only shows that the message comes from this site.
