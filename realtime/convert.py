#!/usr/bin/env -S uv run --script
# /// script
# dependencies = ["pyyaml"]
# ///
"""Convert recorded WebSocket connections of Pydantic AI for the tests.

Usage: convert.py CLONE OUTPUT_DIR NAME=CASSETTE...

CLONE is a checkout of https://github.com/pydantic/pydantic-ai, and CASSETTE a
path below its directory tests/realtime/cassettes without the suffix .yaml.

Each line of the output is a message, {"sent": …} or {"received": …}, or the end
of a connection, {"closed": …}. Audio that was sent has been cut short in the
recordings; of messages in a row that only have such audio, the first remains.
"""

import json
import pathlib
import sys

import yaml

AUDIO = 200  # characters of base64 that remain of a longer piece


def shorten(v):
    if isinstance(v, list):
        return [shorten(x) for x in v]
    if not isinstance(v, dict):
        return v
    v = {k: shorten(x) for k, x in v.items()}
    if "audio" in str(v.get("mimeType") or v.get("mime_type")) and isinstance(v.get("data"), str):
        v["data"] = v["data"][:AUDIO]
    return v


def is_audio(m):
    i = m.get("realtime_input") or m.get("realtimeInput") or {}
    return m.get("type") == "input_audio_buffer.append" or bool(i.get("audio"))


def main():
    clone, out = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    for arg in sys.argv[3:]:
        name, _, source = arg.partition("=")
        data = yaml.load((clone / "tests/realtime/cassettes" / f"{source}.yaml").read_text(), getattr(yaml, "CSafeLoader", yaml.SafeLoader))
        lines, audio = [], False
        for i in data["interactions"]:
            if i["kind"] == "close":
                lines.append({"closed": {"code": i.get("code"), "reason": i.get("reason") or ""}})
                audio = False
                continue
            m = i["data"]
            if i["direction"] == "sent":
                if is_audio(m):
                    if audio:
                        continue
                    audio = True
                else:
                    audio = False
                lines.append({"sent": shorten(m)})
            else:
                audio = False
                lines.append({"received": shorten(m)})
        target = out / f"{name}.jsonl"
        text = "".join(json.dumps(line, ensure_ascii=False, separators=(",", ":")) + "\n" for line in lines)
        target.write_text(text)
        print(f"{target}: {len(lines)} messages, {len(text) // 1024} KiB")


main()
