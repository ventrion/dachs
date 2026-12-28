//go:build !unix

package browser

import (
	"os/exec"

	"github.com/ventrion/dachs/llm"
)

func startWithPipe(*exec.Cmd) (transport, error) {
	return nil, llm.Unsupportedf("starting a browser on this system; start it yourself with --remote-debugging-port=9222 and set Address")
}

func kill(*exec.Cmd) {}
