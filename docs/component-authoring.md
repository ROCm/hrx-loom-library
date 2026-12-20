# Author a reusable component

Place code in the lowest layer that owns its contract. Start with the README
for that layer. [Repository layers](development.md#repository-layers)

## Place the component

| Layer | Owns |
| --- | --- |
| [Motifs](../motif/) | Reusable representations, functions, and templates. |
| [Kernels](../kernel/) | Launchable operations and their calling conventions. |
| [Programs](../program/) | Service policy and execution shared by models. |
| [Models](../model/) | Checkpoint interpretation and model-specific composition. |

Dependencies point toward reusable components. Motifs receive configuration
from their callers as arguments. [Contribution contract](../CONTRIBUTING.md#source-contract)

## Keep tests out of production dependencies

A production provider declares its sources and direct dependencies. A separate
test target depends on that provider and owns the fixtures, scenarios, and
execution profiles. This lets a test change without rebuilding consumers. For
a working kernel and its test declaration side by side, see the
[quantization package BUILD file](../kernel/ggml/quantize/BUILD.bazel).

The production rule declares target artifacts. The test selects an execution
profile and depends on the production provider. It names the production ABI
with a `kernel.decl` and can include independent references through a
`testonly` filegroup. Source policy rejects `check.*` operations and
`_test.loom` files in a production provider. Repository lint checks that
every source-bearing motif and kernel reaches a benchmarkable test.

## Document the owning contract

A package README helps a reader find the entry point, its callers, and the
tests that demonstrate its use. Put layout and lifetime assumptions beside the
declaration that needs them. Put numerical tolerances and their rationale by
the reference or assertion that uses them.

## Connect consumers through dependencies

Consumers depend on the provider that implements the operation. The model
package selects the roots that ship and picks up their dependencies through
Bazel. [Model composition](model-authoring.md#derive-compiler-files-from-provider-dependencies)

## Check the change

After [selecting a compiler](development.md#select-a-compiler), run the
format check and the package's tests at the repository root. For example,
the quantization kernel and its test can be formatted together.

```sh
python dev.py format --fix kernel/ggml/quantize/q8_1_x4_f32.loom kernel/ggml/quantize/q8_1_x4_f32_test.loom
python dev.py test --target=//kernel/ggml/quantize:all -- --config=asan --config=amdgpu
```

Run the component's tests on the target it serves. Use the model's service
check for changes visible to callers, and the benchmark workflow for a
performance comparison. [Build and test](development.md#build-and-check) ·
[Model checks](model-authoring.md#exercise-the-model) ·
[Benchmarking](development.md#sweep-repository-benchmarks)
