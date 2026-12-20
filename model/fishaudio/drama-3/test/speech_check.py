#!/usr/bin/env python3
# Copyright 2026 AMD ROCm™ Software
# SPDX-License-Identifier: MIT

"""Check voice enrollment, concurrent synthesis, and conditioning on a built model."""

import base64
import io
import json
import struct
import wave
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from loom_serve_testing import speech_check as playback
from loom_serve_testing.http_harness import wait_counters


LONG_VOICE_FRAMES = 769


def reference_audio(frames):
    # A deterministic triangle wave crosses the encoder's final frame boundary.
    count = (frames - 1) * 2048 + 17
    period = struct.pack("<128h", *((abs(i - 64) - 32) * 128 for i in range(128)))
    samples = period * (count // 128) + period[: 2 * (count % 128)]
    storage = io.BytesIO()
    with wave.open(storage, "wb") as wav:
        wav.setparams((1, 2, 44100, 0, "NONE", "not compressed"))
        wav.writeframes(samples)
    return storage.getvalue()


def enroll(address, model, voice_id="guide", frames=4, transcript="Hello."):
    # No external recordings are needed. Keep exactly what a client can save.
    boundary = "loom-fish-reference"
    parts = [
        f'Content-Disposition: form-data; name="{name}"\r\n\r\n{value}'.encode()
        for name, value in (
            ("model", model),
            ("id", voice_id),
            ("transcript", transcript),
            ("return_take", "true"),
        )
    ]
    parts.append(
        b'Content-Disposition: form-data; name="file"; filename="guide.wav"\r\nContent-Type: audio/wav\r\n\r\n'
        + reference_audio(frames)
    )
    separator = b"--" + boundary.encode()
    body = (
        b"".join(separator + b"\r\n" + part + b"\r\n" for part in parts)
        + separator
        + b"--\r\n"
    )
    request = Request(
        address.geturl() + "/v1/audio/voices",
        body,
        {"Content-Type": f"multipart/form-data; boundary={boundary}"},
    )
    try:
        with urlopen(request) as response:
            take = json.load(response)["take"]
    except HTTPError as error:
        with error, urlopen(address.geturl() + "/v1/status") as status:
            raise RuntimeError(
                f"enrollment failed: {error.read()!r}. Model status: {json.load(status)['data']}"
            ) from error
    data = base64.b64decode(take, validate=True)
    if (
        data[:8] != b"FISHD3T1"
        or struct.unpack_from("<Q", data, 8)[0] != frames * 20
        or data[16 + frames * 20 :] != transcript.encode()
    ):
        raise AssertionError(
            "enrollment lost the partial reference frame or transcript"
        )
    # audio.cpp b913f2e4, the card's pinned GGUF, and the same PCM fixture.
    # Each row contains the semantic id followed by nine residual book ids.
    expected = [
        (1349, 116, 698, 266, 884, 930, 229, 564, 794, 229),
        (3254, 658, 951, 216, 431, 498, 229, 1011, 46, 708),
        (3254, 658, 572, 176, 431, 498, 600, 40, 776, 843),
        (1231, 993, 870, 429, 393, 260, 887, 624, 91, 517),
    ]
    if frames == 4:
        actual = list(struct.iter_unpack("<10H", data[16 : 16 + 4 * 20]))
        if actual != expected:
            raise AssertionError(
                f"reference encoder disagrees with audio.cpp: {actual}"
            )
    return take


def check_blocks(request, blocks):
    if request.get("speed", 1) == 1:
        # Onset is one acoustic frame. A solo voice can fill a 16-frame
        # waveform batch. Concurrent voices can publish smaller batches.
        if blocks[0] != 2048 or any(
            frames % 2048 or not 0 < frames <= 16 * 2048 for frames in blocks
        ):
            raise AssertionError(f"invalid native Fish delivery: {blocks}")
    elif any(frames % 512 for frames in blocks[:-1]):
        raise AssertionError(
            f"time-stretched Fish delivery split a playback hop: {blocks}"
        )


def check_named_dialogue(address, request, first_take):
    model = request["model"]
    # An enrollment can already have speaker tags. Both occurrences must
    # follow this recording when it moves to a different request position.
    transcript = "<|speaker:12|> Goodbye.\n<|speaker:12|> See you."
    second_take = enroll(address, model, "reply", frames=5, transcript=transcript)
    header_and_codes = base64.b64decode(second_take)[: -len(transcript.encode())]

    def rebound(ordinal):
        text = transcript.replace("speaker:12", f"speaker:{ordinal}").encode()
        return base64.b64encode(header_and_codes + text).decode()

    dialogue = dict(request, input="<|speaker:0|> Hello.\n<|speaker:1|> Goodbye.")
    portable = dict(dialogue)
    del portable["voice"]
    hashes = []
    for names, takes in (
        (["guide", {"id": "reply"}], [first_take, rebound(1)]),
        (["reply", "guide"], [rebound(0), first_take]),
    ):
        selected = playback.render(address, dict(dialogue, voice=names))
        expected = playback.render(address, dict(portable, references=takes))
        if any(
            selected[key] != expected[key]
            for key in ("frames", "take_sha256", "pcm_sha256")
        ):
            raise AssertionError(
                "registered speaker order changed the acoustic codes or PCM"
            )
        hashes.append(selected["pcm_sha256"])
    if hashes[0] == hashes[1]:
        raise AssertionError("reversing distinct speakers did not change the dialogue")
    # References and names share this package's sixteen speaker positions.
    # Repeating a name selects the same immutable recording in each position.
    full = dict(dialogue, input="<|speaker:15|> Good morning.")
    named = playback.render(address, dict(full, voice=["guide"] * 15 + ["reply"]))
    full.pop("voice")
    portable = playback.render(
        address, dict(full, references=[first_take] * 15 + [rebound(2)])
    )
    if named["pcm_sha256"] != portable["pcm_sha256"]:
        raise AssertionError("the sixteenth speaker lost its request-local tag")
    for invalid, diagnostic in (
        (dict(voice=["guide", "reply"], input="<|speaker:2|> Hello."), b"speaker tag"),
        (dict(voice=["guide"] * 16, references=[second_take]), b"sixteen"),
    ):
        body = (
            dict(dialogue, response_format="pcm_native", stream_format="sse") | invalid
        )
        call = Request(
            address.geturl() + "/v1/audio/speech",
            json.dumps(body).encode(),
            {"Content-Type": "application/json"},
        )
        try:
            with urlopen(call) as response:
                raise AssertionError(
                    f"invalid voice selection returned HTTP {response.status}"
                )
        except HTTPError as error:
            if error.code != 400 or diagnostic not in error.read():
                raise


def check_long_voice(address, request):
    # Two complete prompt submissions fit before the successor label. A warm
    # restore replaces both with one copy and produces identical speech.
    model = request["model"]
    named = dict(request, voice="long-guide")
    take = enroll(address, model, named["voice"], frames=LONG_VOICE_FRAMES)
    portable = dict(request, references=[take])
    del portable["voice"]
    first = playback.render(address, named)

    def batches():
        return wait_counters(address, lambda _: True, model=model)["batches"]

    start = batches()
    warm = playback.render(address, named)
    restored = batches()
    uncached = playback.render(address, portable)
    if first != warm or warm != uncached:
        raise AssertionError("long speaker checkpoint changed the delivered speech")
    warm_batches, portable_batches = restored - start, batches() - restored
    if warm_batches >= portable_batches:
        raise AssertionError(
            f"long speaker restore took {warm_batches} batches, uncached took {portable_batches}"
        )
    return named, take


def start_dram(start, acoustic_q8, retained):
    # A 35-layer suffix mixes device and host weights in a four-layer group.
    # Eight retained slots per layer also put shared overflow beyond slot 255.
    acoustic = "q8" if acoustic_q8 else "f16"
    return start(
        f"fish-{acoustic}-35x{retained}",
        "--pool_backing=fixed",
        config={
            "fish.acoustic.q8": acoustic_q8,
            "fish.experts.host_layers": 35,
            "fish.experts.retained": retained,
        },
    )


def check_replay(address, request, expected):
    actual = playback.render(address, request)
    if actual != expected:
        changed = [name for name in expected if actual[name] != expected[name]]
        raise AssertionError(
            f"expert placement changed {changed} for {request['input']!r}"
        )


def qualify(start, document, output):
    """Check speech across cohorts and expert placements at each acoustic precision."""
    model = document["model"]["id"]
    (variant,) = document["variants"].values()
    acoustic_q8 = variant["services"]["speech"]["config"]["fish.acoustic.q8"]
    request = {
        "model": model,
        "voice": "guide",
        "input": "Good evening.",
        "seed": 7,
        "return_take": True,
    }
    with start("fish", config={"fish.experts.host_layers": 0}) as address:
        reference = enroll(address, model)
        check_named_dialogue(address, request, reference)
        # With no performance on the server, reconstruct the prefix from the
        # client's take. The named path can reuse its device checkpoint.
        portable = dict(request, references=[reference])
        del portable["voice"]
        control = playback.render(address, portable)
        long_voice, long_take = check_long_voice(address, request)
        requests = [
            request,
            dict(long_voice, input="The lantern is still burning.", seed=29),
        ]
        first, second = playback.check_cohort(
            address, requests, clients=4, check_blocks=check_blocks
        )
        if first != control or first["take_sha256"] == second["take_sha256"]:
            raise AssertionError(
                "named and portable conditioning or request isolation changed"
            )
        for result in (first, second):
            if (result["rate"], result["channels"]) != (44100, 1):
                raise AssertionError(f"invalid Fish audio format: {result}")
        if all(r["block_frames"][-1] % 8192 == 0 for r in (first, second)):
            raise AssertionError(
                "neither directed performance exercised a short final block"
            )
        speeds = [0.25, 1, 1.5, 4]
        varied = playback.check_cohort(
            address,
            [dict(request, speed=speed) for speed in speeds],
            clients=4,
            check_blocks=check_blocks,
        )
        for speed, stream in zip(speeds, varied, strict=True):
            if (
                stream["frames"] != int(first["frames"] / speed + 0.5)
                or stream["rate"] != first["rate"]
                or stream["take_sha256"] != first["take_sha256"]
            ):
                raise AssertionError(
                    f"incorrect duration, rate, or acoustic take at {speed}x"
                )
        playback.check_cancel(address, dict(requests[1], speed=0.75), request, first)
        accepted = []
        if playback.render(address, request, on_take=accepted.append) != first:
            raise AssertionError("warm replay changed the accepted line")
        continuation = dict(
            portable,
            input="Come inside.",
            history=[base64.b64encode(accepted[0]).decode("ascii")],
        )
        expected_continuation = playback.render(address, continuation)
        playback.check_cancel(
            address,
            dict(
                request,
                input="The fire was burning in the hearth, and the rain was falling outside.",
            ),
            request,
            first,
        )

    # Restart from client-owned takes. Retained banks now serve distinct
    # prompts, single and concurrent prediction, and reuse after cancellation.
    for retained in (8, 0):
        with start_dram(start, acoustic_q8, retained) as address:
            check_replay(address, portable, first)
            check_replay(address, continuation, expected_continuation)
            if retained:
                if (
                    enroll(address, model) != reference
                    or enroll(
                        address, model, long_voice["voice"], frames=LONG_VOICE_FRAMES
                    )
                    != long_take
                ):
                    raise AssertionError(
                        "expert placement changed an enrolled reference"
                    )
                cohort = playback.check_cohort(
                    address, requests, clients=4, check_blocks=check_blocks
                )
                if cohort != [first, second]:
                    raise AssertionError("retained experts changed named speech")
                playback.check_cancel(
                    address, dict(requests[1], speed=0.75), request, first
                )

    # F16 and Q8_0 acoustic weights can yield different speech. Compare
    # each against its own resident render of exactly the same input.
    alternate = not acoustic_q8
    with start(
        "fish-alternate",
        config={"fish.acoustic.q8": alternate, "fish.experts.host_layers": 0},
    ) as address:
        alternate_line = playback.render(address, portable)
    for retained in (8, 0):
        with start_dram(start, alternate, retained) as address:
            check_replay(address, portable, alternate_line)
    return {
        "acoustic_q8": acoustic_q8,
        "line": first,
        "second": second,
        "continuation": expected_continuation,
        "alternate_line": alternate_line,
    }


if __name__ == "__main__":
    playback.installed(qualify)
