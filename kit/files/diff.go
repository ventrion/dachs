package files

import (
	"fmt"
	"slices"
	"strings"
)

const (
	maxDiff      = 100_000   // bytes
	maxDiffCells = 4_000_000 // of the table for comparing lines
	diffContext  = 3
)

// diff shows the difference between two texts in the unified format. For texts
// that differ in very many lines it does not find the shortest one.
func diff(from, to, before, after string) string {
	if before == after || binary([]byte(before)) || binary([]byte(after)) {
		return ""
	}
	a, b := slices.Collect(strings.Lines(before)), slices.Collect(strings.Lines(after))
	ops := compare(a, b)

	var out strings.Builder
	fmt.Fprintf(&out, "--- %s\n+++ %s\n", from, to)
	for start := 0; start < len(ops); {
		if ops[start].kind == ' ' {
			start++
			continue
		}
		// A hunk goes on until there are enough equal lines behind a change.
		end, equal := start, 0
		for ; end < len(ops) && equal <= 2*diffContext; end++ {
			if equal++; ops[end].kind != ' ' {
				equal = 0
			}
		}
		first := max(0, start-diffContext)
		end -= max(0, equal-diffContext)
		var lines strings.Builder
		oldLines, newLines := 0, 0
		for _, op := range ops[first:end] {
			if op.kind != '+' {
				oldLines++
			}
			if op.kind != '-' {
				newLines++
			}
			lines.WriteByte(op.kind)
			lines.WriteString(op.line)
			if !strings.HasSuffix(op.line, "\n") {
				lines.WriteString("\n\\ No newline at end of file\n")
			}
		}
		if out.Len()+lines.Len() > maxDiff {
			out.WriteString("… (the rest of the changes is not shown)\n")
			break
		}
		fmt.Fprintf(&out, "@@ -%s +%s @@\n%s", span(ops[first].a, oldLines), span(ops[first].b, newLines), lines.String())
		start = end
	}
	return strings.ToValidUTF8(out.String(), "\uFFFD")
}

// span prints where a hunk is. An empty one is behind the line that is given.
func span(line, n int) string {
	if n > 0 {
		line++
	}
	return fmt.Sprintf("%d,%d", line, n)
}

type diffOp struct {
	kind byte // ' ', '-' or '+'
	line string
	a, b int // how many lines of both texts come before
}

// compare returns the lines of both texts with what has to be done with them.
func compare(a, b []string) []diffOp {
	var ops []diffOp
	i, j := 0, 0
	add := func(kind byte) {
		op := diffOp{kind: kind, a: i, b: j}
		if kind == '+' {
			op.line = b[j]
		} else {
			op.line = a[i]
		}
		if kind != '+' {
			i++
		}
		if kind != '-' {
			j++
		}
		ops = append(ops, op)
	}
	for i < len(a) && j < len(b) && a[i] == b[j] {
		add(' ')
	}
	endA, endB := len(a), len(b)
	for endA > i && endB > j && a[endA-1] == b[endB-1] {
		endA, endB = endA-1, endB-1
	}
	if n, m := endA-i, endB-j; n > 0 && m > 0 && n*m <= maxDiffCells {
		// common[x][y] is how many lines a[x:] and b[y:] have in common.
		x0, y0 := i, j
		common := make([][]int32, n+1)
		for x := range common {
			common[x] = make([]int32, m+1)
		}
		for x := n - 1; x >= 0; x-- {
			for y := m - 1; y >= 0; y-- {
				if a[x0+x] == b[y0+y] {
					common[x][y] = common[x+1][y+1] + 1
				} else {
					common[x][y] = max(common[x+1][y], common[x][y+1])
				}
			}
		}
		for i < endA && j < endB {
			switch x, y := i-x0, j-y0; {
			case a[i] == b[j]:
				add(' ')
			case common[x+1][y] >= common[x][y+1]:
				add('-')
			default:
				add('+')
			}
		}
	}
	for i < endA {
		add('-')
	}
	for j < endB {
		add('+')
	}
	for i < len(a) {
		add(' ')
	}
	return ops
}
