# Copyright 2026 AMD ROCm™ Software
# SPDX-License-Identifier: MIT

"""Exercise one built Qwen4 preset using provisioned checkpoint assets."""

import argparse
import json
import os
import re
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Barrier
from urllib.parse import urlsplit

from loom_serve_testing.chat import request
from loom_serve_testing.http_harness import control, running_server, wait_status
from loom_serve_testing.model_staging import stage_model

_LOOKUP = {
    "type": "function",
    "function": {
        "name": "find_symbol_definition",
        "description": "Look up the source file of a named symbol.",
        "parameters": {
            "type": "object",
            "properties": {"symbol": {"type": "string"}, "project": {"type": "string"}},
            "required": ["symbol", "project"],
        },
    },
}

# Only the tool replies reveal the distinct paths.
_QUERIES = [
    ("CachePool::acquire_v2", "flux-gpu", "src/memory/pool.cc"),
    ("TensorView::slice", "matrix-runtime", "src/views/range.cc"),
]


def check(address, model, speculative):
    barrier = Barrier(len(_QUERIES))

    def lookup(query):
        symbol, project, path = query
        history = [
            {
                "role": "user",
                "content": (
                    f"Use the tool to look up '{symbol}' in project '{project}'. "
                    "Then output only the file path from the tool result."
                ),
            }
        ]
        barrier.wait()
        call = request(address, project, history, 96, model=model, tools=[_LOOKUP])
        assert call["finish_reason"] == "tool_calls", call
        (invocation,) = call["tool_calls"]
        function = invocation["function"]
        assert function["name"] == _LOOKUP["function"]["name"], call
        assert json.loads(function["arguments"]) == {
            "symbol": symbol,
            "project": project,
        }, call
        history.extend(
            [
                {
                    "role": "assistant",
                    "content": call["text"],
                    "tool_calls": [invocation],
                },
                {
                    "role": "tool",
                    "tool_call_id": invocation["id"],
                    "content": json.dumps({"file": path}),
                },
            ]
        )
        reply = request(address, project, history, 48, model=model, tools=[_LOOKUP])
        assert reply["finish_reason"] == "stop" and not reply["tool_calls"], reply
        assert reply["text"].strip().strip("`") == path, reply
        assert not (call["reasoning_content"] or reply["reasoning_content"])
        assert call["timings"]["cache_n"] == 0
        assert 0 <= reply["timings"]["cache_n"] <= call["usage"]["total_tokens"]
        return call, reply

    with ThreadPoolExecutor(max_workers=len(_QUERIES)) as clients:
        conversations = list(clients.map(lookup, _QUERIES))

    answer = request(
        address,
        "arithmetic",
        [
            {
                "role": "user",
                "content": "A rack holds 17 boxes of 8 cables each and 6 loose cables. "
                "How many cables in total? Give only the number in your final response.",
            }
        ],
        512,
        model=model,
        enable_thinking=True,
    )
    assert answer["reasoning_content"] and answer["finish_reason"] == "stop", answer
    assert re.findall(r"-?\d+(?:\.\d+)?", answer["text"])[-1:] == ["142"], answer
    for turns in [*conversations, (answer,)]:
        proposed = sum(item["timings"].get("draft_n", 0) for item in turns)
        accepted = sum(item["timings"].get("draft_n_accepted", 0) for item in turns)
        if speculative:
            assert 0 < accepted <= proposed, turns
        else:
            assert accepted == proposed == 0, turns


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--server", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--device", default="amdgpu://0")
    parser.add_argument(
        "--assets", type=Path, default=os.environ.get("LOOM_MODEL_ASSETS")
    )
    args = parser.parse_args()
    if args.assets is None:
        parser.error("set LOOM_MODEL_ASSETS or --assets to the provisioned preset")

    with tempfile.TemporaryDirectory(dir=os.environ.get("TEST_TMPDIR")) as directory:
        root = Path(directory)
        card = stage_model(
            args.model.absolute(), args.assets.absolute(), root / "model"
        )
        document = json.loads(card.read_text())
        (preset,) = document["presets"]
        model = document["model"]["id"]
        memory = "43gib" if preset in ("chat", "fp8-dflash2") else "30gib"
        command = [
            str(args.server.absolute()),
            "--model=" + str(card),
            "--device=" + args.device,
            "--memory_bytes=" + memory,
            "--pool_backing=elastic",
            "--workers=2",
            "--listen=127.0.0.1:0",
        ]
        log = root / "server.log"
        with running_server(command, log) as (server, bound):
            if bound is None:
                raise RuntimeError(log.read_text())
            address = urlsplit("http://" + bound)
            while True:
                (row,) = control(address, "GET", "/v1/status", 200)["data"]
                if "error" in row["loom"]:
                    raise RuntimeError(row["loom"]["error"])
                if row["loom"]["registration"] == "ready":
                    break
            check(address, model, preset.endswith("-dflash2"))
            wait_status(
                address, model=model, phase="idle", queued_requests=0, active_requests=0
            )
            (row,) = control(address, "GET", "/v1/status", 200)["data"]
            parameters = row["loom"]["parameters"]["primary"]
            host_bytes = parameters.get("host_bytes", 0)
            assert (host_bytes > 0) == preset.startswith("fp8-paged"), parameters
        assert server.returncode == 0, server.returncode


if __name__ == "__main__":
    main()
