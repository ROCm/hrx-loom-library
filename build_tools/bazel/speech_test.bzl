"""Installed speech model qualification with caller-provisioned checkpoints."""

load("@hrx//build_tools/bazel:python.bzl", "iree_py_test")
load("@hrx//build_tools/bazel:requirements.bzl", "apply_test_requirements")

def speech_model_test(name, model, checker, profile, deps = []):
    """Runs a model's playback cases against its built card and native server.

    Args:
        name: Test target name.
        model: Selected Loom model target providing the card and programs.
        checker: Python test source using the installed speech test harness.
        profile: Loom hardware execution profile for the server.
        deps: Additional dependencies of the model-specific checker.
    """
    card = name + "_card"
    native.filegroup(name = card, srcs = [model], output_group = "model_card")
    requirements = apply_test_requirements(
        {},
        build_requirements = profile.build_requirements,
        resource_group = profile.resource_group,
        run_requirements = profile.run_requirements,
    )
    iree_py_test(
        name = name,
        size = "medium",
        srcs = [checker],
        args = [
            "--server=$(location @loom_sdk//:loom-serve)",
            "--model=$(location :" + card + ")",
        ] + profile.runner_args,
        data = [":" + card, "@loom_sdk//:loom-serve"],
        main = checker,
        resource_group = requirements["resource_group"],
        tags = ["manual"] + requirements["tags"],
        target_compatible_with = requirements["target_compatible_with"],
        deps = ["@hrx//loom/src/loom/serve/testing/loom_serve_testing:speech_check"] + deps,
    )
