// Announce tells search engines which pages have changed since a commit, with
// IndexNow: go run announce/main.go [-n] commit
//
// It waits until the pages are online. With -n it only prints what it would send.
package main

import (
	"bytes"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"os"
	"os/exec"
	"path/filepath"
	"regexp"
	"slices"
	"strings"
	"time"
)

const (
	host = "dachs.ventrion.dev"
	site = "https://" + host + "/"
)

var client = http.Client{Timeout: 30 * time.Second}

func main() {
	args := os.Args[1:]
	dry := len(args) > 0 && args[0] == "-n"
	if dry {
		args = args[1:]
	}
	if len(args) != 1 {
		fail("usage: announce [-n] commit")
	}
	key := key()
	files := changed(args[0])
	if len(files) == 0 {
		fmt.Println("no page has changed")
		return
	}
	urls := make([]string, len(files))
	for i, file := range files {
		urls[i] = site + strings.TrimSuffix(file, "index.html")
	}
	fmt.Println("changed:", strings.Join(urls, " "))
	if dry {
		return
	}
	for _, file := range append(files, "sitemap.xml", key+".txt") {
		online(file)
	}
	send(key, urls)
}

func fail(format string, args ...any) {
	fmt.Printf(format+"\n", args...)
	os.Exit(1)
}

func read(name string) []byte {
	data, err := os.ReadFile(name)
	if err != nil {
		fail("%v", err)
	}
	return data
}

// key returns the key of the site, which is in a file that is named after it.
func key() string {
	names, _ := filepath.Glob("*.txt")
	for _, name := range names {
		if key := strings.TrimSuffix(name, ".txt"); regexp.MustCompile(`^[0-9a-f]{32}$`).MatchString(key) {
			if string(read(name)) != key {
				fail("%s does not contain its name", name)
			}
			return key
		}
	}
	fail("there is no file with a key")
	return ""
}

// changed returns the pages in the sitemap that are different from the commit, or
// have another entry there. If the commit is not known, these are all.
func changed(commit string) []string {
	old, err := exec.Command("git", "show", commit+":sitemap.xml").Output()
	if err != nil {
		fmt.Println("no sitemap in", commit)
	}
	var files []string
	for _, m := range regexp.MustCompile(`<url><loc>`+regexp.QuoteMeta(site)+`(.*?)</loc>.*</url>`).FindAllStringSubmatch(string(read("sitemap.xml")), -1) {
		file := m[1]
		if file == "" {
			file = "index.html"
		}
		before, err := exec.Command("git", "show", commit+":"+file).Output()
		if err != nil || !bytes.Equal(before, read(file)) || !strings.Contains(string(old), m[0]) {
			files = append(files, file)
		}
	}
	return slices.Clip(files)
}

// online waits until a file is served as it is here.
func online(file string) {
	want := read(file)
	last := ""
	for start := time.Now(); time.Since(start) < 8*time.Minute; time.Sleep(10 * time.Second) {
		res, err := client.Get(site + strings.TrimSuffix(file, "index.html"))
		if err != nil {
			last = err.Error()
			continue
		}
		data, err := io.ReadAll(res.Body)
		res.Body.Close()
		if err == nil && res.StatusCode == 200 && bytes.Equal(data, want) {
			return
		}
		last = res.Status
	}
	fail("%s is not online as it is here: %s", file, last)
}

func send(key string, urls []string) {
	body, err := json.Marshal(map[string]any{"host": host, "key": key, "keyLocation": site + key + ".txt", "urlList": urls})
	if err != nil {
		fail("%v", err)
	}
	last := ""
	for try := range 3 {
		time.Sleep(time.Duration(try) * 20 * time.Second)
		res, err := client.Post("https://api.indexnow.org/indexnow", "application/json; charset=utf-8", bytes.NewReader(body))
		if err != nil {
			last = err.Error()
			continue
		}
		text, _ := io.ReadAll(io.LimitReader(res.Body, 1000))
		res.Body.Close()
		last = res.Status + " " + string(text)
		if res.StatusCode == 200 || res.StatusCode == 202 {
			fmt.Println("sent:", last)
			return
		}
		if res.StatusCode < 500 && res.StatusCode != 403 { // 403: the key may not have been found yet
			break
		}
	}
	fail("IndexNow: %s", last)
}
