# GGML tensor format motifs

These motifs describe GGML in-memory encodings independently of a file
container or launch ABI. GGUF carries persistent weight encodings; backends
also use transient activation encodings. Loaders and command programs resolve
containers into buffers and representation facts before calling this layer.

The reusable boundary separates packed codes from their scales, affine
metadata, and physical addressing. A consumer can retain a header or code
packet across multiple activation rows, stage it in shared memory, and choose
where to apply coefficients and rounding. Buffer readers and retained-carrier
readers share the format interpretation without imposing a contraction schedule
or an expanded-weight allocation.

The [Q4_0 block reader](q4_0.loom) returns one scale and 32 signed codes.
Every 18-byte record holds sixteen low nibbles, followed in channel order
by the high nibbles of the same bytes. Code 8 represents zero. A vocabulary
projection can reuse the decoded block across several draft tokens.

Q4_K and Q5_K share a 16-byte affine header across the eight groups in a
256-weight block. A kernel that has loaded the four header words can keep
them in registers and select coefficients for each group with one call.
Flash-Next does this inside its expert projection.
[Expert projection](../../../model/Qwen/Qwen3.8-Flash-Next/program/kernel/expert_block.loom)

```loom
%scale, %minimum = func.call @ggml_q4_k_scaled_metadata(%header, %group) : (vector<4xi32>, index) -> (f32, f32)
```

A kernel reading from a buffer can call `ggml_q4_k_load_scale_minimum` for
one group at the block's byte origin and then load either 16-code half with
`ggml_q4_k_load_codes16` or `ggml_q5_k_load_codes16`. The corresponding
`load_chunk16` functions return a half-group and its coefficients together.
For a complete group,
`ggml_q4_k_load_group32` and `ggml_q5_k_load_group32` return 32 unsigned
codes, the F32 scale, and the F32 minimum. The value of each weight is
`scale * code - minimum`. These group readers take a row byte origin, a
block ordinal within the row, and a group ordinal from 0 through 7. A caller
that already holds the block's byte origin passes it with block ordinal zero.

Q6_K uses two signed scales per 32 weights. `ggml_q6_k_load_group32` returns
the 32 centered codes in channel order, both signed byte scales, and the
block factor widened from F16 to F32. The first scale covers channels 0–15,
and the second covers 16–31. An integer dot product can use the codes
directly. A consumer materializing weights computes each half's F32
coefficient as `signed_scale * block_factor` and multiplies its codes by
that coefficient. [Q6_K projection](../../../kernel/attention/qwen3_5/projection.loom)

A projection that retains the Q6_K coefficients can use
`ggml_q6_k_load_codes4` or `ggml_q6_k_load_codes8` to load consecutive
centered F32 codes. For example, eight-code packet 3 reads channels 24–31
and uses the second coefficient. A consumer working with packed integers
can call `ggml.q6_k.load_packed_codes` with a word count and the first word
within the group. Each returned word holds four codes in channel order,
one per byte, biased by 32. Both reads cover exactly the requested span
of each code plane. [Q6_K format](q6_k.loom)

An embedding reading original Q8_0 rows can use `ggml.q8_0.decode_row_packet`.
Pass the number of channels per packet, the table, the row's byte offset, and
the packet ordinal within that row. Widths 1, 2, 4, 8, 16, and 32 divide the
32-code record. For example, packet 4 at width 8 selects the first eight
channels of the next record and uses that record's F16 scale. The result is
an F32 vector. Inkling keeps its four-channel packets for a row reduction,
and Flash-Next rounds its eight-channel packets directly into BF16 residuals.

A projection that keeps Q8_0 codes and scales separate can call
`ggml.q8_0.block_offsets` with its matrix origin, row stride, and block
coordinates. Original records advance 34 bytes for each block. In the
prepared layout four rows share a group. Each block advances eight bytes
in its scale plane and 128 bytes in its code plane. The returned offsets
include the matrix origin. A row reader uses `ggml.q8_0.block_strides` to
advance through successive blocks while choosing its own arithmetic.

An IQ4_NL lookup passes the byte offset of an 18-byte block to
`ggml_iq4_nl_decode_f32` and gets 32 scaled values in channel order.
Flash-Next uses the same reader for checkpoint and cached rows and rounds
the result to BF16 when publishing activations. A consumer accumulating
integer products can use `ggml_iq4_nl_block` to apply the scale later.

The NVFP4 reader fetches a sixteen-weight chunk from the original 36-byte
GGML record. A matrix kernel can retain the packed bits while staging its
activations. A dot-product kernel can decode the signed integer codes and
apply the coefficient once to the packet sum.

The `nvfp4_bf16` provider decodes the same packet into sixteen scaled BF16
weights, including signed zeros. `ggml_nvfp4_bf16_codebook()` returns the
immutable 2 KiB table of exact products. A kernel can read it from executable
storage or receive it as a read-only binding. Both paths call
`ggml_nvfp4_scaled_bf16(codebook, scale, packed)` and use the same table bytes.

The planar Q8_1 publisher puts the signed bytes for all rows first, followed
by one F32 scale and one F32 sum of the signed codes per 32 values. For
finite activations with a representable signed-byte code, it rounds the
binary32 quotient to the nearest integer, with halfway values rounded away
from zero. A zero scale produces zero codes. A quotient just below 8.5 can
round to 8.5 in binary32 and then to the integer 9. All four register layouts
use the same `vector.symmetric.quantize` operation. Target legalization selects
either a strict native division sequence or the integer-corrected reference
sequence without exposing that choice to the publisher.

A projection can read the same 32-channel block from several token rows
with `ggml.q8_1_planar.gather_rows32`. Pass the full matrix dimensions
(up to 8192 rows and 8192 groups per row) and the logical row indices
in the order the workitem consumes them.
Repeated rows are valid. For a tile described by its first row and a lane mask,
`ggml.q8_1_planar.load_rows32` reads slot `i` from `first_row + (i ^ mask)`.
A zero mask reads consecutive rows. For example, a four-row tile starting
at 8 with mask 1 visits rows 9, 8, 11, and 10. Computing each coordinate
alongside its load keeps a separate vector of row addresses out of the kernel.
Both readers return zero codes, scale, and sum for absent rows or groups.
The Q6_K projection reuses codes and scales across output channels. Affine
formats also consume the code sums.

The [scaled F16 activation format](scaled_f16.loom) stores contiguous F16
rows with a separate pair of F32 scale words per row. For finite values,
`ggml_scaled_f16_scales` computes a packing scale of `2^-e` and inverse
`2^e`, with `e = clamp(floor(log2(max_abs)) - 13, 0, 100)`. A zero row
uses unit scales. The cap permits overflow to infinity for very large
inputs. The workgroup collective `ggml.scaled_f16.publish_row` computes
the peak and writes a single live row. Each lane reads adjacent groups of
four values on both passes.

Each source owns its byte layout, alignment, element interpretation, and
upstream provenance. Consumers declare each format provider whose public
symbols they use; an aggregate dependency does not re-export its symbols.
Word carriers in the halfword-aligned Q5_1, Q6_K, and Q8_0 formats use
`align(2)` views. A carrier's `i32` type describes its bits; it does not make
packed records four-byte aligned. Q4_K/Q5_K readers require naturally aligned
word origins, and the Q8_1 x4 representation contains aligned `i32` words.
The [format checks](test/) use independent scalar-byte interpretations and
exercise both lane-dependent and uniform packed addresses.
[Component authoring](../../../docs/component-authoring.md) covers declarations
and the shared build/test workflow.

The [GGUF specification](https://github.com/ggml-org/ggml/blob/30bf8685ed4eb0a47f2b06229543327749904150/docs/gguf.md)
describes the container boundary.
