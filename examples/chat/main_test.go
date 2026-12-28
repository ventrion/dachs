package main

import (
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"

	"github.com/ventrion/dachs/agenttest"
	"github.com/ventrion/dachs/store"
)

func Test(t *testing.T) {
	h, err := handler(agenttest.Script(), &store.Memory{})
	if err != nil {
		t.Fatal(err)
	}
	srv := httptest.NewServer(h)
	defer srv.Close()
	resp, err := http.Get(srv.URL)
	if err != nil {
		t.Fatal(err)
	}
	defer resp.Body.Close()
	if page, _ := io.ReadAll(resp.Body); resp.StatusCode != 200 || !strings.Contains(string(page), "<title>Chat") {
		t.Errorf("%s\n%.500s", resp.Status, page)
	}
}
