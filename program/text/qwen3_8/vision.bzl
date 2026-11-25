# Copyright 2026 AMD ROCm™ Software
# SPDX-License-Identifier: MIT

"""Compose the Qwen3.8 image command and its private encoder entries."""

load("//build_tools/bazel:defs.bzl", "loom_library")

def qwen38_vision_projector(name, command, config, attention):
    """Links one checkpoint's typed command, request geometry, and attention schedule."""
    loom_library(
        name = name,
        srcs = [
            command,
            "//program/text/qwen3_8:vision_encoder.loom",
        ],
        deps = [
            config,
            attention,
            "//motif/vision/qwen3_8:attention",
            "//motif/vision/qwen3_8:ffn",
            "//motif/vision/qwen3_8:merger",
            "//motif/vision/qwen3_8:normalization",
            "//motif/vision/qwen3_8:patch",
            "//motif/vision/qwen3_8:resize",
            "//motif/vision/qwen3_8:workspace",
        ],
    )
