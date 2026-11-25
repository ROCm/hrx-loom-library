# Copyright 2026 AMD ROCm™ Software
# SPDX-License-Identifier: MIT
"""Check image ordering and checkpoint recall on an installed Inkling server."""

import argparse
import base64
import json
from pathlib import Path
import re
from urllib.error import HTTPError
from urllib.request import Request, urlopen
from uuid import uuid4


def image(path):
    data = base64.b64encode(path.read_bytes()).decode("ascii")
    return {"type": "image_url", "image_url": {"url": "data:image/png;base64," + data}}


def text(value):
    return {"type": "text", "text": value}


def check(origin, model, red, blue, green):
    prefix = "vision-" + uuid4().hex

    def request(method, path, session=None, body=None, checkpoint=None):
        headers = {"Content-Type": "application/json", "X-Loom-Model": model}
        if session:
            headers["X-Loom-Session"] = prefix + "-" + session
        if checkpoint:
            headers["X-Loom-Checkpoint"] = checkpoint
        data = json.dumps(body).encode() if body is not None else None
        try:
            with urlopen(Request(origin + path, data=data, headers=headers, method=method)) as response:
                return json.load(response)
        except HTTPError as error:
            raise RuntimeError(f"{method} {path}: {error.code} {error.read().decode()}") from error

    def ask(messages, session, checkpoint=None):
        body = {"model": model, "messages": messages, "temperature": 0, "seed": 17,
                "reasoning_effort": 0, "max_tokens": 256}
        reply = request("POST", "/v1/chat/completions", session, body, checkpoint)
        choice = reply["choices"][0]
        if choice["finish_reason"] != "stop":
            raise AssertionError(choice)
        return choice["message"], reply["usage"]["prompt_tokens_details"]["cached_tokens"]

    def colors(message, expected):
        actual = re.findall(r"\b(?:red|blue|green|yellow)\b", message["content"].lower())
        if actual != expected:
            raise AssertionError((message["content"], expected))

    evidence = {}
    for label, images, expected in (
        ("forward", [red, blue], ["red", "blue"]),
        ("reverse", [blue, red], ["blue", "red"]),
        ("repeat", [red, blue, red], ["red", "blue", "red"]),
    ):
        content = [text("I will show you some pictures.")]
        for number, picture in enumerate(images, 1):
            content.extend([text(f"Picture {number}:"), picture])
        content.append(text("List the solid colors of the pictures in order. Reply only with the color names, separated by commas."))
        reply, _ = ask([{"role": "user", "content": content}], label)
        colors(reply, expected)
        evidence[label] = reply["content"]

    # The saved assistant transcript contains no color names. Both forks must
    # recover the visual information from precisely the same retained state.
    history = [{"role": "user", "content": [
        red, text("Remember this first image."), blue,
        text("Remember the second one too. For now, answer only this arithmetic question: what is six times seven?"),
    ]}]
    ack, _ = ask(history, "origin")
    if not re.fullmatch(r"42[.!]?", ack["content"].strip()) or re.search(
        r"\b(red|blue)\b", ack.get("reasoning_content") or "", re.IGNORECASE
    ):
        raise AssertionError(ack)
    checkpoint = prefix + "-images"
    path = "/v1/checkpoints/" + checkpoint
    position = request("POST", path, "origin")["position"]
    try:
        for ordinal, expected in (("first", "red"), ("second", "blue")):
            question = f"What color was the {ordinal} image? Reply with the color word only."
            reply, reused = ask(history + [ack, {"role": "user", "content": question}], ordinal, checkpoint)
            colors(reply, [expected])
            if reused != position or not position:
                raise AssertionError((ordinal, reused, position))
            evidence[ordinal] = {"answer": reply["content"], "cached_tokens": reused}
        # A new image follows a retained stop token. Its token span belongs
        # to the new suffix even though the two earlier images are replayed.
        for label, picture in (("green", green), ("blue", blue)):
            followup = {"role": "user", "content": [
                picture, text("What color fills this new image? Reply with only its color, in one word."),
            ]}
            reply, reused = ask(history + [ack, followup], "new-" + label, checkpoint)
            colors(reply, [label])
            if reused != position:
                raise AssertionError((label, reused, position))
            evidence["new_" + label] = {"answer": reply["content"], "cached_tokens": reused}
    finally:
        request("DELETE", path)
    return evidence


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("url", help="HTTP origin of the running server")
    parser.add_argument("model", help="registered Inkling model ID")
    parser.add_argument("red", type=Path, help="solid-red landscape PNG")
    parser.add_argument("blue", type=Path, help="solid-blue portrait PNG")
    parser.add_argument("green", type=Path, help="distinct solid-green PNG for a later turn")
    args = parser.parse_args()
    print(json.dumps(check(args.url.rstrip("/"), args.model, image(args.red), image(args.blue), image(args.green)), indent=2))
