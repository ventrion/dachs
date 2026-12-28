package web

import "net/url"

func Markdown(page string) string {
	_, text := markdown(page, &url.URL{Scheme: "https", Host: "x.example"})
	return text
}
