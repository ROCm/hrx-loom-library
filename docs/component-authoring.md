# Author a reusable component

This guide uses the existing Q8 quantization package to show where code goes,
how tests stay independent, and how model cards follow dependencies. Commands
run from the repository root after [selecting an SDK or source checkout](development.md#select-a-compiler).

## Place the component

| Path | Owns |
| --- | --- |
| `motif/` | Reusable representations, functions, and templates without a launch ABI. |
| `kernel/` | Launchable operations and their ABI contracts. |
| `target/` | Concrete identities shared by composition leaves that bind the same external target symbols. |
| `program/` | Service policy and executable compositions shared by models. |
| `model/<publisher>/<model>/` | Model-specific parameter interpretation and composition. |

Dependencies point toward reusable components; shared code has no dependency
back on a model. Motifs receive configuration facts from their callers. The
[contribution contract](../CONTRIBUTING.md#source-contract) explains these
boundaries and the source documentation expected at each layer.

## Keep tests out of production dependencies

The [quantization package](../kernel/ggml/quantize/) has one implementation and
an adjacent test source:

```text
kernel/ggml/quantize/
  BUILD.bazel
  README.md
  q8_1_x4_f32.loom
  q8_1_x4_f32_test.loom
```

Its [BUILD file](../kernel/ggml/quantize/BUILD.bazel) separates their ownership:

```starlark
load("@hrx//loom/target/amdgpu:execution_profiles.bzl", "AMD_GPU_HARDWARE_PROFILE")
load("//build_tools/bazel:defs.bzl", "loom_kernel_library", "loom_test")

package(default_visibility = ["//visibility:public"])

loom_kernel_library(
    name = "q8_1_x4_f32",
    srcs = ["q8_1_x4_f32.loom"],
    targets = ["@hrx//loom/target/amdgpu:gfx11-generic"],
    deps = ["//motif/format/ggml:q8_1_x4"],
)

loom_test(
    name = "q8_1_x4_f32_checks",
    srcs = ["q8_1_x4_f32_test.loom"],
    execution_profiles = [AMD_GPU_HARDWARE_PROFILE],
    deps = [":q8_1_x4_f32"],
)
```

The production rule builds reusable bytecode and target artifacts. The test
rule owns cases, scenarios, benchmarks, and their execution profile. Its
`kernel.decl` names the production ABI, resolved through `deps`. Shared
independent oracles can be `testonly` filegroups in `test/` and enter only the
test rule's `srcs`.

A test edit changes its test module and result while leaving production
archives and consuming models cached. Repository source checks reject
`check.*` operations and `_test.loom` inputs in production providers.
`dev.py lint` checks that each motif and kernel reaches a benchmarkable test.

Shapes are inputs to a parameterized implementation; cases and scenarios
provide workload coverage. Related ABIs can share a source file and helpers.
The target list above chooses compiled artifact checks for this package;
execution profiles choose where its test module runs.

## Size work from the lanes that share it

In Flash-Next convolution, one subgroup reads a 128-channel head. Its lane
count sets the vector width, and four such subgroups form a workgroup. Both
the launch configuration and the kernel body can query the selected target.

```loom
%width = index.constant 128 : index
%lanes = target.subgroup.size : index
%channels_per_lane = index.div %width, %lanes : index
%lane = kernel.subgroup.lane.id : index
%first = index.mul %lane, %channels_per_lane : index
%values = vector.load %head[%first] : view<128xbf16> -> vector<[%channels_per_lane]xbf16>
```

On a 32-lane target each lane loads four channels. On a 64-lane target it
loads two. A schedule with four 32-lane subgroups laid out in shared memory
can express that requirement on its template with
`requires [#target.subgroup.size<32>]`. Independent writers covering a fixed
workgroup can index their elements directly with `kernel.workitem.id<x>`.
[Convolution and recurrence](../model/Qwen/Qwen3.8-Flash-Next/program/kernel/gdn.loom),
[shared-memory window](../model/Qwen/Qwen3.8-Flash-Next/program/kernel/gdn_window.loom).

## Document the owning contract

A directory README explains its purpose, composition boundaries, and rules
unique to that package, with a short link to the shared workflow. Each test's
leading comment explains the behavior and independent oracle, including any
non-obvious numerical or storage contract. A blank line separates that overview
from the first operation. Scenarios carry the individual shapes and cases;
comments beside reference helpers and assertions carry detailed error budgets.

## Connect consumers through dependencies

A model program depends on the kernel provider, such as
`//kernel/ggml/quantize:q8_1_x4_f32`. That provider brings its motif dependencies.
The model's `loom_model` declaration names its program roots and selects source
or module representations. [Qwen's BUILD file](../model/Qwen/Qwen3.8-27B/BUILD.bazel)
is a complete example.

For provider-derived compositions, Bazel analysis supplies the transitive
compiler file lists. After changing dependencies:

```sh
python dev.py model-card --fix
python dev.py model-card --check
```

The generated paths are repository-relative. Model facts, acquisition origins,
variants, presets, and asset locks remain authored. The
[model-card guide](model-authoring.md#derive-compiler-files-from-provider-dependencies)
explains representation selection and publication paths. Other models can
adopt this declaration incrementally; explicit file mappings remain supported.

## Express repeated layers once

A model command can traverse its checkpoint with an explicitly unrolled
`scf.for`. Its induction variable can select a named parameter, a layer
implementation, or a draft feature tap. When the bounds and choices are fixed
by the checkpoint, preparation resolves them before issuing GPU work. Live
token and span counts can still drive indirect dispatches within each layer.

The index in a weight name identifies the checkpoint layer. State can have a
different numbering. In a model with three recurrent layers followed by one
attention layer, recurrent state slots 0, 1, 2, and 3 belong to checkpoint
layers 0, 1, 2, and 4. The replay command derives the weight name from the
state slot.

```loom
scf.for %slot = [%zero to %state_count step %one] unroll {
  %preceding_attention = index.div %slot, %recurrent_per_group : index
  %layer = index.add %slot, %preceding_attention : index
  %conv = command.parameter %weights, "blk.{}.ssm_conv1d.weight"[%layer] : view<32768xf32>
  // Replay this slot with its convolution weight.
}
```

Mixed-quantization checkpoints introduce another per-layer choice. A variant
can supply the format from its tensor directory. When some layers use Q4_K
and others use Q6_K, the command can bind the named byte view once and refine
it inside the selected projection.

```loom
%bytes = scf.select %wide_down, %q6_bytes, %q4_bytes : index
%down = command.parameter %weights, "blk.{}.ffn_down.weight"[%layer] : view<[%bytes]xi8>
scf.if %wide_down {
  %q6 = view.refine %down : view<[%bytes]xi8> -> view<19353600xi8>
  // Use the Q6_K projection.
} else {
  %q4 = view.refine %down : view<[%bytes]xi8> -> view<13271040xi8>
  // Use the Q4_K projection.
}
```

The byte counts here come from a particular checkpoint. Two projections in
the same layer can have different formats. When preserving an existing packed
parameter layout, keep the named lookups in their original order. Moving a
lookup to its first dispatch can change its packed offset even if every
dispatch still selects the same kernel. The prepared command shows the
parameter names, byte ranges, dispatch operands, and barriers that must agree.

A bound view also carries the logical extent of a tensor. For example, a
2,304-channel gain occupies 4,608 bytes in BF16 or 9,216 bytes in FP32.
Inkling’s model command binds the matching view and selects the typed
normalization kernel when recording the command. The kernel takes a
`const Gain*` and multiplies in FP32 for either storage type. A helper
that needs the original extent can take the view directly.
`command.parameter.base` returns the suffix from the start of the named
parameter to the end of its binding, even when called on a subview. Two
views of that binding can overlap.

Qwen uses a group index for its alternating layer types. Inkling uses a visit
index because multiple visits share checkpoint weights. Both keep this policy
with the model and call the numerical kernels through ordinary program
dependencies. [Qwen decode](../model/Qwen/Qwen3.8-27B/program/model_decode.loom),
[Inkling layer traversal](../model/thinkingmachines/Inkling-2-Mini/program/target_layers.loom).

## Check the change

```sh
python dev.py format --fix kernel/ggml/quantize/q8_1_x4_f32.loom kernel/ggml/quantize/q8_1_x4_f32_test.loom
python dev.py test --target=//kernel/ggml/quantize:all -- --config=asan --config=amdgpu
```

`dev.py test` checks repository formatting, authoring lint, layer policy, benchmark
reachability, and generated cards before running the selected Bazel tests.
`python dev.py hook` installs the pre-commit checks for staged Loom formatting
and generated cards. Small component checks use fixtures rather than full
model weights; model package builds also leave weight acquisition to
`loom-fetch`.

The [benchmark workflow](development.md#sweep-repository-benchmarks) covers
explicit measurements, and [model authoring](model-authoring.md#exercise-the-model)
covers complete model tests. Component correctness, model behavior, and
performance measurements have separate evidence requirements.
