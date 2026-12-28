#!/usr/bin/env -S uv run --script
# /// script
# dependencies = ["pyyaml"]
# ///
"""Convert recorded cassettes of Pydantic AI to the format of package replay.

Usage: convert.py CLONE OUTPUT_DIR NAME=CASSETTE...

CLONE is a checkout of https://github.com/pydantic/pydantic-ai, and CASSETTE a
path below its tests directory without the suffix .yaml.
"""

import base64
import email
import json
import pathlib
import sys

import yaml

KEEP = {"content-type", "x-goog-upload-url", "retry-after", "retry-after-ms", "location", "x-request-id", "x-amzn-errortype", "x-amzn-requestid", "x-amzn-bedrock-input-token-count"}


class Loader(getattr(yaml, "CSafeLoader", yaml.SafeLoader)):
    """Leaves timestamps as the strings they are."""


Loader.yaml_implicit_resolvers = {
    first: [r for r in resolvers if r[0] != "tag:yaml.org,2002:timestamp"]
    for first, resolvers in Loader.yaml_implicit_resolvers.items()
}


def content(message):
    """Return the body of a request or response, and whether it is base64."""
    if "parsed_body" in message:  # an older format
        return message["parsed_body"], False
    body = message.get("body")
    if body is None or body == "":
        return None, False
    if isinstance(body, dict) and body.get("type") == "none":
        return None, False
    if isinstance(body, dict) and "type" in body and "content" in body:
        if body["type"] in ("json", "text"):
            return body["content"], False
        if body["type"] == "binary":  # hexadecimal
            return base64.b64encode(bytes.fromhex(body["content"])).decode(), True
        if body["type"] in ("base64", "bytes"):
            c = body["content"]
            if isinstance(c, bytes):
                c = base64.b64encode(c).decode()
            return c.replace("\n", ""), True
        raise SystemExit(f"unknown body type {body['type']}")
    if isinstance(body, dict) and "string" in body:
        body = body["string"]
    if isinstance(body, bytes):
        try:
            return body.decode(), False
        except UnicodeDecodeError:
            return base64.b64encode(body).decode(), True
    return body, False


def upload(message, body, encoded):
    """Describe a request that is not JSON without the data in it.

    A form becomes an object with its fields, where a file is "name (type)", and
    anything else {"type": …}. This is what Tape.Diff makes of requests, too.
    """
    kind = ""
    for k, v in (message.get("headers") or {}).items():
        if k.lower() == "content-type":
            kind = v[0] if isinstance(v, list) else v
    if not kind or "json" in kind or body is None or kind.startswith(("text/", "application/x-www-form-urlencoded")):
        return body
    if not kind.startswith("multipart/form-data"):
        return {"type": kind}
    data = base64.b64decode(body) if encoded else body.encode()
    form = {}
    for part in email.message_from_bytes(b"Content-Type: " + kind.encode() + b"\r\n\r\n" + data).get_payload():
        name = part.get_param("name", header="content-disposition")
        if part.get_filename() is not None:
            value = f"{part.get_filename()} ({part.get_content_type()})"
        else:
            value = part.get_payload(decode=True).decode()
        form.setdefault(name, []).append(value)
    return {k: v[0] if len(v) == 1 else v for k, v in form.items()}


def main():
    clone, out = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    for arg in sys.argv[3:]:
        name, _, source = arg.partition("=")
        data = yaml.load((clone / "tests" / f"{source}.yaml").read_text(), Loader)
        exchanges = []
        for i in data["interactions"]:
            req, resp = i["request"], i["response"]
            status = resp["status"]
            if isinstance(status, dict):
                status = status["code"]
            header = {}
            for k, v in (resp.get("headers") or {}).items():
                if k.lower() in KEEP:
                    header[k.lower()] = v[0] if isinstance(v, list) else v
            x = {"method": req["method"].upper(), "url": req["uri"], "status": status, "header": header}
            body = upload(req, *content(req))
            if body is not None:
                x["request"] = body
            body, encoded = content(resp)
            if body is not None:
                x["response"] = body
            if encoded:
                x["base64"] = True
            exchanges.append(x)
        target = out / f"{name}.json"
        text = json.dumps({"source": source, "exchanges": exchanges}, ensure_ascii=False, indent=1)
        target.write_text(text + "\n")
        print(f"{target}: {len(exchanges)} exchanges, {len(text) // 1024} KiB")


main()
