# Copyright 2026 AMD ROCm™ Software
# SPDX-License-Identifier: MIT

"""Compose the Qwen3.8 image service and device projector."""

load("//build_tools/bazel:defs.bzl", "loom_library")

def qwen38_vision(name, checkpoint, attention):
    """Declare <name>_prepare and <name>_commands with the same checkpoint."""
    loom_library(
        name = name + "_prepare",
        srcs = ["//program/text/qwen3_8:vision_prepare.loom"],
        data = ["weights.loom"],
        deps = [
            checkpoint,
            "//program/text/qwen3_8:vision_stages",
        ],
    )
    loom_library(
        name = name + "_commands",
        srcs = [
            attention,
            "//program/text/qwen3_8:vision_encoder.loom",
            "//program/text/qwen3_8:vision_grid.loom",
            "//program/text/qwen3_8:vision_projector.loom",
        ],
        deps = [
            checkpoint,
            "//motif/schedule:workgroup_budget",
            "//motif/vision/qwen3_8:attention",
            "//motif/vision/qwen3_8:ffn",
            "//motif/vision/qwen3_8:key_value",
            "//motif/vision/qwen3_8:merger",
            "//motif/vision/qwen3_8:normalization",
            "//motif/vision/qwen3_8:patch",
            "//motif/vision/qwen3_8:resize",
            "//motif/vision/qwen3_8:workspace",
            "//target:matrix",
        ],
    )
