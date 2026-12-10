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

### Row-scaled F16

Use `//kernel/ggml/quantize:scaled_f16_f32` to prepare a row-major F32 activation
matrix for the [scaled F16 projections](../linear/). Supply disjoint buffers with
`rows * width` F32 inputs, `rows * 2` F32 scale words, and `rows * width` F16
outputs. The channel width spans 4 through 65,536 in packets of four values.
The kernel writes the live rows. The matrix consumer owns any additional rows
needed for its physical tile.

```loom
kernel.launch @ggml_quantize_scaled_f16_f32[%rows](%rows, %width, %input, %scales, %packed) : [index](index, index, buffer, buffer, buffer)
```

The direct entry uses one 256-thread workgroup per row. It accepts up to
8,192 rows within the dispatch budget. If expert routing or another producer
can make the row count larger, pass the available workgroup count to the
bounded entry. Both forms disable the launch for zero rows and produce the
same bytes. The bounded form supports up to 2,097,152 rows with a budget of
1 through 8,192 workgroups.

```loom
kernel.launch @ggml_quantize_scaled_f16_f32_bounded[%rows, %budget](%rows, %width, %input, %scales, %packed) : [index, index](index, index, buffer, buffer, buffer)
```

For a prompt whose live count is produced on the device, load the rounded
physical extent after the producer and pass the live row count as a view. The producer guarantees
`0 <= live <= padded <= 8192`. Only live rows need input storage. The
packer writes positive zero halves and two zero scales for each padding row.
A zero physical extent leaves both output buffers untouched.

```loom
%panel_rows = view.load %padded[0] : view<1xi32> -> i32
kernel.launch @ggml_pack_scaled_f16_prompt[%panel_rows](%live, %width, %input, %scales, %packed) : [i32](view<1xi32>, index, buffer, buffer, buffer)
```

The first scale word multiplies each input before conversion to F16. Its
reciprocal in the second word restores the scale after the contraction.
A kernel that already holds a row of F32 values in registers can compute
the scales and write packed F16 directly from those registers. Each lane
supplies the peak absolute value of the channels it owns.

```loom
%peak = kernel.workgroup.reduce<maxnumf> %lane_peak : f32
%scale, %inverse = func.call pure @ggml_scaled_f16_scales(%peak) : (f32) -> (f32, f32)
```

A live row of zeros gets two unit scales. The producer chooses what to
publish for an inactive row. For example, gated normalization can leave its
payload untouched and publish two zero scale words when the consumer skips
inactive rows. A kernel with F32 input already in a buffer can delegate
both passes over the row to `ggml.scaled_f16.publish_row`.
[Format and collective](../../../motif/format/ggml/scaled_f16.loom) ·
[Fused normalization and packing](../../recurrent/qwen3_5/gdn_gate_scaled_f16.loom)

Expert routing can leave partly filled or unused tiles in a matrix. The
routed packer accepts a `tiles × 2` I32 directory. Each entry gives the
expert ID and the number of live rows at the start of its tile. Supply the
tile count, tile height, and channel width at launch so specialization can
select the packing geometry.

```loom
kernel.launch @ggml_quantize_scaled_f16_f32_routed[%tiles, %tile_rows, %width](%tiles, %tile_rows, %width, %input, %scales, %packed, %directory) : [index, index, index](index, index, index, buffer, buffer, buffer, buffer)
```

For an occupied tile, live rows use the ordinary row-scaled F16 format.
Each remaining row gets positive zero halves and two unit scales, so the
next matrix multiply can read a whole tile. A negative expert ID leaves
the entire tile untouched. The directory and the three matrix buffers are
disjoint. The tile height is positive, the total capacity is at most
2,097,152 rows, and zero tiles disable the launch. The same channel-width
limits apply as for the dense packer. [Routed packer](scaled_f16_routed.loom)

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
