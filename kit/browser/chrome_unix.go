//go:build unix

package browser

import (
	"os"
	"os/exec"
	"syscall"
	"time"
)

// startWithPipe starts a browser that is controlled through a pipe. So there
// is no port that others on the machine could connect to, and the browser ends
// when this program does.
func startWithPipe(cmd *exec.Cmd) (transport, error) {
	commandsR, commandsW, err := os.Pipe()
	if err != nil {
		return nil, err
	}
	answersR, answersW, err := os.Pipe()
	if err != nil {
		commandsR.Close()
		commandsW.Close()
		return nil, err
	}
	cmd.ExtraFiles = []*os.File{commandsR, answersW}
	cmd.SysProcAttr = &syscall.SysProcAttr{Setpgid: true} // to be able to end all of its processes
	err = cmd.Start()
	commandsR.Close()
	answersW.Close()
	t := newPipe(answersR, commandsW)
	if err != nil {
		t.close()
		return nil, err
	}
	return t, nil
}

// kill ends all processes of a browser and waits until they are gone.
func kill(cmd *exec.Cmd) {
	if cmd.Process == nil {
		return
	}
	for range 100 {
		if syscall.Kill(-cmd.Process.Pid, syscall.SIGKILL) != nil {
			return
		}
		time.Sleep(10 * time.Millisecond)
	}
}
