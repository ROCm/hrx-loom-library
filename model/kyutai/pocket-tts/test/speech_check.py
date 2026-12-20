#!/usr/bin/env python3
# Copyright 2026 AMD ROCm™ Software
# SPDX-License-Identifier: MIT

"""Exercise built Pocket providers with externally provisioned parameters.

The regression checks whole PCM responses, seeded replay under changing request
membership, voice-prefix reuse, request rejection, cancellation, and retirement.
The card, lock, providers, and this checker determine Bazel's cache identity.
Checkpoint payloads remain in the caller's provisioned installation.
"""

import hashlib
import http.client
import json

from loom_serve_testing import speech_check as playback
from loom_serve_testing.http_harness import wait_status


def speech(address, request, *, status=200):
    connection = http.client.HTTPConnection(address.hostname, address.port)
    try:
        connection.request(
            "POST",
            "/v1/audio/speech",
            json.dumps(request),
            {"Content-Type": "application/json"},
        )
        with connection.getresponse() as response:
            if response.status != status:
                raise AssertionError(f"HTTP {response.status}: {response.read()!r}")
            if status != 200:
                return json.loads(response.read())
            if response.getheader("Content-Type") != "audio/pcm;rate=24000;channels=1":
                raise AssertionError(f"unexpected audio format: {response.headers}")
            pcm = response.read()
            alignment = 3840 if request.get("speed", 1) == 1 else 2
            if not pcm or len(pcm) % alignment or not any(pcm):
                raise AssertionError(
                    f"invalid PCM16 response length or silence: {len(pcm)} bytes"
                )
            return pcm
    finally:
        connection.close()


def check(address, model, voices, output):
    request = {
        "model": model,
        "input": "Good day.",
        "seed": 42,
        "response_format": "pcm",
    }
    # Startup has already registered originals through the native upload path.
    reference = {
        voice: speech(address, {**request, "voice": voice}) for voice in voices
    }
    singleton = speech(address, {**request, "voice": [{"id": voices[0]}]})
    if singleton != reference[voices[0]]:
        raise AssertionError("singleton voice selection changed Pocket PCM")
    rejected = speech(
        address, {**request, "voice": [voices[0], voices[-1]]}, status=400
    )
    if "one voice" not in str(rejected):
        raise AssertionError(f"expected a single-voice diagnostic: {rejected}")
    for voice, pcm in reference.items():
        (output / f"{voice}.pcm").write_bytes(pcm)

    requests = [{**request, "voice": voice} for voice in voices]
    streams = playback.check_cohort(address, requests, clients=4)
    for voice, stream in zip(voices, streams, strict=True):
        if stream["pcm_sha256"] != hashlib.sha256(reference[voice]).hexdigest():
            raise AssertionError(f"raw PCM and streaming disagree for {voice}")
        if (stream["rate"], stream["channels"]) != (24000, 1):
            raise AssertionError(f"unexpected stream geometry for {voice}: {stream}")

    speeds = (0.25, 1.0, 1.5, 4.0)
    varied = playback.check_cohort(
        address, [dict(requests[0], speed=speed) for speed in speeds], clients=4
    )
    for speed, stream in zip(speeds, varied, strict=True):
        if (stream["rate"], stream["frames"]) != (
            24000,
            int(streams[0]["frames"] / speed + 0.5),
        ):
            raise AssertionError(f"unexpected playback duration or rate at {speed}x")
    if varied[1] != streams[0]:
        raise AssertionError("explicit native speed changed the waveform")

    changed = speech(address, {**request, "voice": voices[0], "seed": 43})
    if changed == reference[voices[0]]:
        raise AssertionError("a distinct request seed reused the same PCM")

    # Each sentence fits a chunk; together they require multiple chunk restores.
    paragraph = {**request, "voice": voices[0], "input": "Good day. " * 20}
    complete = speech(address, paragraph)
    if speech(address, paragraph) != complete:
        raise AssertionError("text-chunk replay changed PCM")
    if len(complete) <= max(map(len, reference.values())):
        raise AssertionError(
            "paragraph output did not extend beyond one short utterance"
        )
    faster = {**paragraph, "speed": 1.375}
    scaled = playback.render(address, faster)
    raw = speech(address, faster)
    if (scaled["frames"], scaled["pcm_sha256"]) != (
        int(len(complete) / (2 * faster["speed"]) + 0.5),
        hashlib.sha256(raw).hexdigest(),
    ):
        raise AssertionError(
            "scaled playback lost samples across text chunks or transports"
        )
    playback.check_cancel(address, faster, requests[0], streams[0])

    result = speech(address, {**request, "voice": "unregistered-voice"}, status=404)
    if "error" not in result:
        raise AssertionError(f"missing voice has no diagnostic: {result}")
    for override in (
        {"input": ""},
        {"speed": 4.01},
        {"instructions": "whisper"},
        {"input": "word " * 5000},
    ):
        result = speech(
            address, {**request, "voice": voices[0], **override}, status=400
        )
        if "error" not in result:
            raise AssertionError(f"rejected request has no diagnostic: {result}")
    if playback.render(address, requests[-1]) != streams[-1]:
        raise AssertionError("rejected request changed subsequent playback")
    wait_status(address, phase="idle", queued_requests=0, active_requests=0)
    return {
        "voices": {
            voice: {"bytes": len(pcm), "sha256": hashlib.sha256(pcm).hexdigest()}
            for voice, pcm in reference.items()
        },
        "paragraph": {
            "bytes": len(complete),
            "sha256": hashlib.sha256(complete).hexdigest(),
        },
        "cohort_replay": True,
        "chunk_replay": True,
        "cancellation_retired": True,
        "invalid_requests_rejected": 6,
    }


def qualify(start, document, output):
    """Check all stock voices, then reconstruct a multi-chunk performance from cold."""
    (preset,) = document["presets"].values()
    service = document["variants"][preset["variant"]]["services"][preset["service"]]
    model = document["model"]["id"]
    voices = list(service["voices"])
    with start("pocket") as address:
        result = check(address, model, voices, output)
    paragraph = {
        "model": model,
        "voice": voices[0],
        "input": "Good day. " * 20,
        "seed": 42,
    }
    with start("pocket-restarted", "--pool_backing=fixed") as address:
        cold = playback.render(address, paragraph)
    if (cold["frames"] * 2, cold["pcm_sha256"]) != (
        result["paragraph"]["bytes"],
        result["paragraph"]["sha256"],
    ):
        raise AssertionError("reconstructing the prefix changed the paragraph")
    return result


if __name__ == "__main__":
    playback.installed(qualify)
