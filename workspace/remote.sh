# The functions of the scripts that a Remote workspace sends to a POSIX shell.
# In front of them stand: t, a random word; k, the marker of this script; dir,
# the working directory; rw, "w" or "r"; and places, a function that calls
# belongs for every further directory.

# say writes a line about the script itself to its output, fail one with a
# status and the reason. After ready the output belongs to the command.
say() { printf '\035%s %s\n' "$t" "$1"; }
ready() { say ok; }
fail() {
	say "!$(printf '%s' "$2" | tr '\n' ' ')"
	exit "$1"
}

# base goes to the working directory. root is its real path.
base() {
	if [ -n "$dir" ]; then cd -- "$dir" 2>/dev/null || fail 13 "$dir: no such directory"; fi
	root=$(pwd -P && printf x) root=${root%?x}
}

# climb goes to directory $1, or as far as it exists. rest is what is missing.
climb() {
	rest='' d=$1
	case $d in /*) ;; *) d=./$d ;; esac
	until cd -P -- "$d" 2>/dev/null; do
		if [ -d "$d" ]; then fail 4; elif [ -e "$d" ]; then fail 7; elif [ -L "$d" ]; then fail 3; fi
		rest=/${d##*/}$rest d=${d%/*}
		d=${d:-/}
	done
	case $rest/ in */../* | */./*) fail 3 ;; esac
}

# locate goes to the directory of file $1 and sets b to its name there. If $2 is
# "follow", b is not a symbolic link. h is the real path, w tells whether the
# file may be changed. A file outside of the workspace is refused.
locate() {
	cd -- "$root" 2>/dev/null || fail 13 "$root: no such directory"
	p=$1 n=0
	while :; do
		case $p in
		/) d=/ b=. ;;
		*/*) d=${p%/*} b=${p##*/} d=${d:-/} ;;
		*) d=. b=$p ;;
		esac
		climb "$d"
		[ "$2" = follow ] && [ -z "$rest" ] && [ -L "./$b" ] || break
		n=$((n + 1))
		[ "$n" -lt 40 ] || fail 14
		p=$(readlink "./$b" && printf x) p=${p%?x}
		case $p in ?*/) p=${p%/} ;; esac
	done
	if [ "$b" = .. ]; then cd .. && b=.; fi
	h=$(pwd -P && printf x) h=${h%?x} h=${h%/}$rest
	if [ "$b" != . ]; then h=$h/$b; fi
	h=${h:-/} most=0 w='' holds=''
	belongs "$root" "$rw"
	places
	[ -n "$w" ] || fail 5
}

# belongs sets w to $2 if h is in directory $1 and in no smaller one, and holds
# if it is the other way round. $1 can also be a single file.
belongs() {
	q=$(
		cd -- "$root" && if [ -z "$1" ] || [ -d "$1" ]; then
			cd -P -- "${1:-.}" && pwd -P && printf x
		else
			cd -P -- "${1%/*}/" && pwd -P && printf f
		fi 2>/dev/null
	) || return 0
	case $q in
	*x) q=${q%?x} q=${q%/} ;;
	*) q=${q%?f} q=${q%/}/${1##*/} ;;
	esac
	case $h/ in
	"$q"/*) if [ "${#q}" -ge "$most" ]; then most=${#q} w=$2; fi ;;
	*) case $q/ in "$h"/*) holds=1 ;; esac ;;
	esac
}
writable() {
	[ "$w" = w ] || fail 11
	[ -w . ] || fail 4
}
movable() {
	if [ "$h" = / ] || [ "${#h}" = "$most" ]; then fail 12; fi
	[ -z "$holds" ] || fail 15
	writable
}
exists() { [ -z "$rest" ] && { [ -e "./$b" ] || [ -L "./$b" ]; }; }

# try runs a command whose failure ends the script.
try() { r=$("$@" 2>&1) || fail 20 "$r"; }

# describe prints type and permissions, size and time of files, after $1.
describe() {
	word=$1
	shift
	if stat -c %f / >/dev/null 2>&1; then
		stat -c "$word%f %s %Y %n" "$@"
	else
		stat -f "$word%Xp %z %m %N" "$@"
	fi
}
# entries describes what is in the current directory, each entry after a slash
# and the random word.
entries() {
	if stat -c %f / >/dev/null 2>&1; then
		find . ! -name . -prune -exec stat -c "/$t %f %s %Y %n" {} +
	else
		find . ! -name . -prune -exec stat -f "/$t %Xp %z %m %N" {} +
	fi
}

# strays prints the processes that have marker $1. Where there is no /proc it
# prints those of the group of process $2.
strays() {
	if [ -r /proc/self/environ ]; then
		for f in $(grep -ls -e "$1" /proc/[0-9]*/environ); do
			f=${f#/proc/}
			echo "${f%/environ}"
		done
	else
		g=$(ps -o pgid= -p "$2")
		ps -A -o pid=,pgid= | while read -r p q; do
			if [ "$q" = "$((g))" ] && [ "$p" != "$2" ]; then echo "$p"; fi
		done
	fi
}

# finish kills them all.
finish() {
	n=0
	while s=$(strays "$1" "$2") && [ -n "$s" ] && [ "$n" -lt 100 ]; do
		kill -9 $s 2>/dev/null
		n=$((n + 1))
	done
}

# stop ends script $2, whose marker is $1, and gives it $3 tenths of a second to
# clean up.
stop() {
	n=0
	if [ "$3" -gt 0 ]; then kill $(strays "$1" "$2") 2>/dev/null; fi
	while [ "$n" -lt "$3" ] && kill -0 "$2" 2>/dev/null; do
		sleep 0.1 2>/dev/null || sleep 1
		n=$((n + 1))
	done
	# The process is there before it has the marker.
	for i in 1 2 3 4 5 6 7 8 9 10; do
		finish "$1" "$2"
		if [ -n "$2" ]; then kill -0 "$2" 2>/dev/null || return 0; fi
		sleep 0.1 2>/dev/null || sleep 1
	done
	[ -z "$2" ]
}
