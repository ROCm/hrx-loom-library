# Copyright 2026 AMD ROCm™ Software
# SPDX-License-Identifier: MIT

"""Compose the Qwen3.8 image command and its private encoder entries."""

load("//build_tools/bazel:defs.bzl", "loom_library")

def qwen38_vision_projector(name, checkpoint, config, attention):
    """Compose the typed GGUF projector with request geometry and a head schedule."""
    loom_library(
        name = name,
        srcs = [
            checkpoint,
            attention,
            "//program/text/qwen3_8:vision_encoder.loom",
            "//program/text/qwen3_8:vision_projector.loom",
        ],
        deps = [
            config,
            "//motif/vision/qwen3_8:attention",
            "//motif/vision/qwen3_8:ffn",
            "//motif/vision/qwen3_8:key_value",
            "//motif/vision/qwen3_8:merger",
            "//motif/vision/qwen3_8:normalization",
            "//motif/vision/qwen3_8:patch",
            "//motif/vision/qwen3_8:resize",
            "//motif/vision/qwen3_8:workspace",
        ],
    )
