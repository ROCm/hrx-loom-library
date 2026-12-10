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
    formats = {
        ".png": "image/png",
        ".jpg": "image/jpeg",
        ".jpeg": "image/jpeg",
        ".webp": "image/webp",
        ".gif": "image/gif",
        ".pam": "image/x-portable-arbitrarymap",
    }
    media_type = formats.get(path.suffix.lower())
    if media_type is None:
        raise ValueError(f"Expected one of {', '.join(formats)} for {path}")
    data = base64.b64encode(path.read_bytes()).decode("ascii")
    return {"type": "image_url", "image_url": {"url": f"data:{media_type};base64,{data}"}}


def text(value):
    return {"type": "text", "text": value}


def check(origin, model, red, blue, green, readings=(), photo_pair=()):
    if photo_pair:
        (_, first_subject), (_, second_subject) = photo_pair
        if first_subject.casefold() == second_subject.casefold():
            raise ValueError("Expected photographs with different subjects")
    prefix = "vision-" + uuid4().hex

    def request(method, path, session=None, body=None, checkpoint=None, *, expected_error=None):
        headers = {"Content-Type": "application/json", "X-Loom-Model": model}
        if session:
            headers["X-Loom-Session"] = prefix + "-" + session
        if checkpoint:
            headers["X-Loom-Checkpoint"] = checkpoint
        data = json.dumps(body).encode() if body is not None else None
        try:
            with urlopen(Request(origin + path, data=data, headers=headers, method=method)) as response:
                if expected_error is not None:
                    raise AssertionError((path, expected_error, response.status))
                return json.load(response)
        except HTTPError as error:
            details = error.read()
            if error.code == expected_error:
                return json.loads(details)
            raise RuntimeError(f"{method} {path}: {error.code} {details.decode()}") from error

    def ask(messages, session, checkpoint=None, *, limit=256, options=None):
        body = {"model": model, "messages": messages, "temperature": 0, "seed": 17,
                "max_tokens": limit, **({"reasoning_effort": 0} if options is None else options)}
        reply = request("POST", "/v1/chat/completions", session, body, checkpoint)
        choice = reply["choices"][0]
        if choice["finish_reason"] != ("length" if limit == 1 else "stop"):
            raise AssertionError(choice)
        return choice["message"], reply["usage"]["prompt_tokens_details"]["cached_tokens"]

    def colors(message, expected):
        actual = re.findall(r"\b(?:red|blue|green|yellow)\b", message["content"].lower())
        if actual != expected:
            raise AssertionError((message["content"], expected))

    # A fixed-effort image renderer silently accepts contradictory settings.
    # Send a real image so this exercises the incremental rendering path.
    conflict = {"model": model, "messages": [{"role": "user", "content": [red, text("Name its color.")]}],
                "reasoning_effort": "high", "chat_template_kwargs": {"reasoning_effort": 0}}
    error = request("POST", "/v1/chat/completions", "conflicting-effort", conflict, expected_error=400)["error"]
    if error["code"] != "INVALID_ARGUMENT" or "Conflicting reasoning_effort values" not in error["message"]:
        raise AssertionError(error)
    evidence = {"conflicting_effort": error["message"]}
    if readings:
        def read_sign(reading, session, options=None):
            sign, expected = reading
            prompt = text("Read the sign. Reply with only the printed word and number.")
            history = [{"role": "user", "content": [sign, prompt]}]
            message, _ = ask(history, session, limit=512, options=options)
            actual = message["content"].strip()
            if actual.casefold() != expected.casefold():
                raise AssertionError((session, actual, expected))
            return message

        evidence["signs"] = [read_sign(reading, f"sign-{n}")["content"].strip() for n, reading in enumerate(readings)]
        efforts = {}
        for label, options in (
            ("default", {}),
            ("high", {"reasoning_effort": "high"}),
            ("numeric", {"reasoning_effort": 0.37}),
            ("nested", {"reasoning_effort": "minimal", "chat_template_kwargs": {"reasoning_effort": 0.1}}),
        ):
            efforts[label] = read_sign(readings[0], "effort-" + label, options)
        # The publisher template produces the same prompt in both cases.
        if efforts["default"] != efforts["high"]:
            raise AssertionError("Default and explicit high differ on the same greedy image request")
        evidence["effort_answers"] = {label: reply["content"] for label, reply in efforts.items()}

    def fork(origin, history, questions):
        checkpoint = prefix + "-" + origin
        path = "/v1/checkpoints/" + checkpoint
        position = request("POST", path, origin)["position"]
        try:
            for label, content, expected in questions:
                reply, reused = ask(history + [{"role": "user", "content": content}], label, checkpoint)
                word = reply["content"].strip().removesuffix(".").casefold()
                if word != expected.casefold():
                    raise AssertionError((label, reply["content"], expected))
                if reused != position or not position:
                    raise AssertionError((label, reused, position))
                evidence[label] = {"answer": reply["content"], "cached_tokens": reused}
        finally:
            request("DELETE", path)

    for label, images, expected in (
        ("forward", [red, blue], ["red", "blue"]),
        ("reverse", [blue, red], ["blue", "red"]),
        ("repeat", [red, blue, red], ["red", "blue", "red"]),
    ):
        content = [text("I will show you some pictures.")]
        for number, picture in enumerate(images, 1):
            content.extend([text(f"Picture {number}:"), picture])
        content.append(text("List the solid colors of the pictures in order. Reply only with the color names, separated by commas."))
        history = [{"role": "user", "content": content}]
        reply, _ = ask(history, label)
        colors(reply, expected)
        evidence[label] = reply["content"]
        if label == "forward":
            # Both branches start after the same ordinary completed turn. Only
            # the new upload differs, so the prior answer cannot reveal it.
            question = text("What color fills this new image? Reply with only its color, in one word.")
            fork(label, history + [reply], [("new_green", [green, question], "green"), ("new_blue", [blue, question], "blue")])

    # Keep the first seven pictures and all text identical. Numbering identifies
    # the requested span without giving the model its color.
    seven = [red, blue, red, blue, red, blue, red]
    last = text("What is the solid color of the LAST picture? Reply with only that color word.")
    for label, final_image in (("blue", blue), ("green", green)):
        content = []
        for number, picture in enumerate([*seven, final_image], 1):
            content.extend([text(f"Picture {number}:"), picture])
        history = [{"role": "user", "content": [*content, last]}]
        answer, _ = ask(history, "eighth-" + label)
        colors(answer, [label])
        evidence["eighth_" + label] = answer["content"]
    overflow = {"model": model, "messages": [{"role": "user", "content": [*seven, blue, green, last]}]}
    error = request("POST", "/v1/chat/completions", "ninth", overflow, expected_error=400)["error"]
    if error["code"] != "INVALID_ARGUMENT" or "8 image" not in error["message"]:
        raise AssertionError(error)
    evidence["ninth"] = error["message"]

    def recall(session, content, questions):
        history = [{"role": "user", "content": content}]
        acknowledgment, _ = ask(history, session, limit=1)
        # A subject named anywhere in the saved turn would give away the answer.
        for field in ("content", "reasoning_content"):
            words = acknowledgment.get(field) or ""
            for _, _, subject in questions:
                if re.search(rf"\b{re.escape(subject)}\b", words, re.I):
                    raise AssertionError((session, acknowledgment))
        fork(session, history + [acknowledgment], questions)

    recall("origin", [
        text("First picture:"), red, text("Second picture:"), blue,
        text("I will ask about these pictures in my next message."),
    ], [
        (ordinal, f"What color was the {ordinal} image? Reply with the color word only.", expected)
        for ordinal, expected in (("first", "red"), ("second", "blue"))
    ])
    if photo_pair:
        question = ("What is the main subject of the {ordinal} photograph? "
                    "Answer with the animal or the person’s occupation, in one word.")
        for order, photos in (("forward", photo_pair), ("reverse", photo_pair[::-1])):
            (first, first_subject), (second, second_subject) = photos
            session = "photo-" + order
            recall(session, [
                text("First photograph:"), first, text("Second photograph:"), second,
                text("Remember both photographs. I will ask about one of them next."),
            ], [
                (f"{session}-{ordinal}", question.format(ordinal=ordinal), subject)
                for ordinal, subject in (("first", first_subject), ("second", second_subject))
            ])
    return evidence


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("url", help="HTTP origin of the running server")
    parser.add_argument("model", help="registered Inkling model ID")
    parser.add_argument("red", type=Path, help="solid-red landscape PNG")
    parser.add_argument("blue", type=Path, help="solid-blue portrait PNG")
    parser.add_argument("green", type=Path, help="distinct solid-green PNG for a later turn")
    parser.add_argument("--read", nargs=2, metavar=("IMAGE", "TEXT"), action="append", default=[],
                        help="check an independently encoded printed sign, repeatable")
    parser.add_argument("--photo-pair", nargs=4, metavar=("IMAGE_A", "SUBJECT_A", "IMAGE_B", "SUBJECT_B"),
                        help="check two different one-word subjects in both upload orders")
    args = parser.parse_args()
    readings = [(image(Path(path)), expected) for path, expected in args.read]
    photo_pair = ()
    if args.photo_pair:
        first, first_subject, second, second_subject = args.photo_pair
        photo_pair = ((image(Path(first)), first_subject), (image(Path(second)), second_subject))
    result = check(args.url.rstrip("/"), args.model, image(args.red), image(args.blue), image(args.green), readings, photo_pair)
    print(json.dumps(result, indent=2))
