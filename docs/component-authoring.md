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

Run the component's tests on the target it serves. Use the model's service
check for changes visible to callers, and the benchmark workflow for a
performance comparison. [Build and test](development.md#build-and-check) ·
[Model checks](model-authoring.md#exercise-the-model) ·
[Benchmarking](development.md#sweep-repository-benchmarks)
