# GGML Quantization Kernels

This package contains launchable quantization entry points matching GGML
representations and operation contracts. The physical layouts and reusable
encode/decode bodies live in [`motif/format/ggml/`](../../../motif/format/ggml/).

Quantization kernels own the externally visible conversion semantics, shape
contract, launch configuration, and buffer ABI. Format motifs own byte layout,
block access, and reusable encode/decode computation. Keeping that boundary
explicit lets compatibility entry points and native fused kernels share the
same representation code without sharing an execution contract.

### Planar Q8_1

Use `//kernel/ggml/quantize:q8_1_planar_f32` before a matrix projection
that consumes planar Q8_1 activations. A single dispatch packs every
contiguous row. The input holds `rows * width` F32 values. The width is a
multiple of 32 in the range 32 through 262,144. There can be up to 8,192
rows. A zero row count disables the dispatch.

```loom
kernel.launch @ggml_quantize_q8_1_planar_f32[%rows, %width](%rows, %width, %activations, %packed) : [index, index](index, index, buffer, buffer)
```

Allocate `rows * (width / 32) * 40` bytes for the result. The first
`rows * width` bytes hold the signed codes from all rows. Each block of 32
has two F32 metadata words after the code plane, its half-rounded scale and
the sum of its signed codes. A fused producer with a register-resident
block can publish these same bytes directly with the [format motif](../../../motif/format/ggml/q8_1_planar.loom).

### Q8_1 x4

The bounded x4 entry adds a caller-owned workgroup budget to the configuration
ABI while preserving the conversion and buffer contract. Groups stride through
physical records, reusing their shared scratch after a workgroup barrier. The
budget is clamped to useful records and does not change quantization order.

The production source documents its upstream reference and ABI. Adjacent
[`q8_1_x4_f32_test.loom`](q8_1_x4_f32_test.loom) owns the nonzero correctness
cases and representative benchmarks through a `loom_test` dependency on the
production library. BUILD declarations keep those test inputs out of reusable
archives and model closures, with target coverage independent of execution.

The [quantization checks](test/) add exact byte-level oracles for rounding,
scale/sum metadata, and physical ordering through the production launch ABI.
Small guarded fixtures exercise native, access, and race execution without
model parameters.
