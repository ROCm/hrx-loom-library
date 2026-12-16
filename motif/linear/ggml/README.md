# GGML block contractions

Q4_K and Q5_K use the same affine contraction: a signed integer dot of the
nonnegative weight codes with Q8_1 activation codes, followed by the two scales
and the stored activation-sum correction. The format accessors remain in
[`motif/format/ggml`](../../format/ggml/); this package owns how their packets
participate in a complete projection.

When a projection has already unpacked 32 signed weight and activation
codes, `ggml_dot_i8x32` returns their exact I32 dot product. A fused gate
and up projection can reuse one activation packet for both weight banks.

```loom
%gate_dot = func.call pure @ggml_dot_i8x32(%gate_codes, %input_codes) : (vector<32xi8>, vector<32xi8>) -> (i32)
%up_dot = func.call pure @ggml_dot_i8x32(%up_codes, %input_codes) : (vector<32xi8>, vector<32xi8>) -> (i32)
```

The caller applies the scales and any minimum correction, sums each bank's
contributions, and applies the checkpoint's activation to the gate. Link
[`//motif/linear/ggml:affine_dot`](affine_dot.loom) for the integer operation.

For a complete Q4_K or Q5_K group against planar Q8_1, the same library
also supplies the affine contraction. A kernel can keep its own weight
reader, lane reduction, and launch geometry.

```loom
%partial = template.apply<@ggml.qk.affine_q8_1_planar_dot>(%weights, %weight_scale, %weight_minimum, %activations, %activation_scale, %code_sum) : (vector<32xi8>, f32, f32, vector<32xi8>, f32, f32) -> (f32)
```

`%code_sum` is the sum of the 32 signed activation codes before scaling.
The motif multiplies the integer dot by the weight scale, subtracts
`weight_minimum * code_sum`, then multiplies by the activation scale.
This order preserves small differences between the first two products.

Planar Q8_1 stores signed activation codes separately from their F32 scales.
Q6_K uses two signed weight scales per 32 codes. `ggml_q6_k_q8_1_half_dots`
returns the exact I32 contraction for each 16-code half. A projection can
reuse its weight coefficients across tokens and choose when to round each
product. The Qwen3.5 attention value projection rounds both products before
adding them.

The [planar Q8_1 projection](q8_1_planar_panels.loom) serves five weight
formats. The kernel fixes the input width, token and channel tile sizes, and
GGUF tensor type at preparation. The width alone sets the workgroup size
through `ggml_q8_1_planar_projection_workgroup_size`. Each launch supplies its
live row and output counts to `ggml_q8_1_planar_projection_grid`. For example,
a 1,280-channel input uses 64 workitems whether one token or eight arrive.
The budget covers the entire grid. X assigns workers to token tiles first,
then Y divides the remaining budget among output tiles. With a four-token tile
and a budget of 512, moving from four live tokens to five admits two token
groups and at most 256 output groups per token group. Each worker strides
over its remaining output tiles. Increasing Y gives more workers the same
activation panel and reduces the number of output tiles each worker visits.
A zero budget disables the launch. The kernel body applies
`ggml.q8_1_planar.panels` with the same dimensions, the tensor type, and
an overwrite or accumulate argument.

Each worker gathers its token tile once and retains the activations across
its output panels. One 32-code weight group then serves every token in the
tile. The [row contraction](q8_1_planar_rows.loom) reads the weight group,
applies its format's dot product across the activation rows, and reduces
the contributions from 32 lanes. When several groups contribute, workitems
sum their partials in group order. If a tile has more token and output slots
than workitems, each workitem advances by the workgroup size to its next slot.
Link the projection schedule together with the weight providers used by the
kernel.

For SwiGLU, `ggml.q8_1_planar.swiglu.panels` takes the same tile dimensions,
the gate and up weight banks, and a single destination. Each worker gathers
its activation tile once, projects it through both banks, and writes
`silu(gate) * up` directly. When several waves share a tile, each bank has
one partial per wave and output element in workgroup memory. Both full-sized
intermediate tensors and the separate activation dispatch disappear.
[Single- and multi-wave example](../../../kernel/ggml/linear/test/planar_swiglu_test.loom)

A projection with a custom activation can call `ggml.q8_1_planar.dot_rows32` twice
on the same activation codes, scales, and sums. Each call takes one decoded
weight group and returns one F32 contribution per input row, in the supplied
row order. The caller can therefore reduce and store the gate partials before
loading the up weights. It owns the final activation, such as SiLU or tanh-GELU.
The `@dot_two_weight_banks` example loads two activation rows once, applies
different signed weights and scales to each projection, and checks both
results in their original row order. This entry point lets a model reuse the
arithmetic while retaining its measured workgroup grid and output layout.
[Paired projection example](../../../kernel/ggml/linear/test/planar_test.loom)

| GGUF tensor type | Weight contribution for one 32-value group |
| --- | --- |
| Q4_K (12), Q5_K (13) | Subtract the minimum times the stored activation-code sum from the weight-scaled integer dot, then apply the activation scale. |
| Q6_K (14) | Round the low 16-code product, fuse the high product into it, then apply the activation scale. |
| Q4_0 (2), Q8_0 (8) | Multiply the two scales, then apply their product to the signed integer dot. Q4_0 centers its packed nibbles once for all selected rows. |

A K-quant row contains whole 256-value records. Q4_0 and Q8_0 accept any
whole 32-value record. All five support partial token and channel tiles. The
reduction uses descending XOR distances within each logical 32-lane group
and adds the group results in order. Profiles with F64 arithmetic can
specialize `ggml.q6k.q8_1_planar.widen_product` when fused F32 is unavailable.
The [execution example](../../../kernel/ggml/linear/test/planar_test.loom)
shows the launch and checks its scores against closed-form references.

The [vocabulary projection](vocabulary.loom) uses the same activation and
weight providers to score the last token of several requests together. The
caller supplies the selected input rows, the first destination span, and the
vocabulary chunk. A row equal to the input row count leaves that destination
untouched. Chunk and stripe widths specialize at preparation. Each workgroup
has one 32-lane group per 1,024 input elements, rounded up, and stages each
selected activation group once for the whole chunk.

The two output views can start anywhere in their buffers. Each active span
gets its scores and one pair per vocabulary chunk containing the best score's
F32 bits and the lowest token ID attaining it. The score row can end partway
through the final chunk. Columns between the vocabulary and the physical row
end receive −3e38 and never win. The [execution example](../../../kernel/ggml/linear/test/vocabulary_test.loom)
projects nonconsecutive, shared, and inactive input rows into both views.

When a model reads request descriptors to select those rows, the order of
the reads matters. A kernel that already has a vector of row indices can
use `ggml.q8_1_planar.gather_rows32`. Repeated indices are valid and an
out-of-range index supplies zeros. When each lane selects rows in its own
order, read one descriptor, check that the row and group are in range,
and call `ggml_q8_1_planar_load_block32` inside the same unrolled loop.
That keeps each address next to its load and the activation packets live
across the vocabulary chunk. All selected rows can then use the same
decoded weight packet with `ggml.q8_1_planar.group_dot`. A lane publishing
scores looks up just the span it owns. [Planar Q8_1 accessors](../../format/ggml/q8_1_planar.loom)

Sixteen lanes own one 256-value weight block. A 32-lane subgroup visits two
blocks per iteration, and a 64-lane subgroup visits four. Two lanes split each
32-value affine group, each applying half its minimum correction. Incomplete
iterations mask absent blocks before reading their inputs. The caller supplies
256-thread groups and the exact launch grid described by each source.

Q5 supports raw channel-major blocks and groups of eight interleaved channels.
Its four-row path reads and decodes each weight packet once, retains four dot
accumulators, and publishes four rows. The single-row and four-row schedules
share the physical format and affine arithmetic. Model-specific matrix and
cohort schedules can compose the same format contracts independently.

Q6_K has three schedules with different reuse boundaries. The F32 activation
path shares four activation packets across two output channels. The Q8_1 path
assigns one output channel to each 32-lane cluster, retaining low/high packed
weight words across two dot4 packets. The 64-lane `block4` path instead advances
across four weight blocks per iteration. Each has a four-row form with separate
accumulators and common immutable weight addresses. Block-level primitives
remain available to model-specific cohort and output-reduction schedules.
These scalar and integer-dot forms use the signed carrier decoder without
first rounding weights to F16 or materializing an expanded tensor.

The Q6_K/Q8_1 x4 panel template retains a row-by-panel accumulator bank around
that same block decoder. Immutable weight packets serve the row cohort, and
activation packets serve multiple output panels. The caller specializes a
cohort of 1–32 rows, provides 256-workitem groups, and chooses their population.
The motif derives its bounded accumulator bank and useful grid from that row
count, so launch geometry and traversal share one shape contract. Groups
stride over output tiles; partial tiles mask channels before loads and stores
while keeping clustered reductions outside the divergent mask. K and N remain
arguments, and the execution context supplies subgroup width. This template
does not choose the caller's worker budget or a concrete target record.

Q8_0 contracts raw signed-byte records with Q8_1 x4 activations. Eight lanes
own one 32-value block, so a subgroup advances four blocks on wave32 or eight
on wave64. One subgroup reduces an output channel, masking absent blocks and
tail channels before reads. The launch can dispatch fewer token rows than
the supplied buffer capacity without touching the remaining rows.

BF16 projection rows consume the original Q8 codes exactly, accumulate each
K32 dot in F32, and apply the block scale in F32. The panel dot decodes a
weight block once and reuses it across consecutive live input rows. The
caller supplies the activation range, scale and code byte strides, and row
capacity. A final partial panel reads only live inputs. The single-row form
uses the same accumulation order with one accumulator.

Cohort forms accept a row-bank extent fixed by model composition before JIT.
Q5 raw/channel8 schedules decode each weight packet before applying it to all
rows. Q6 Q8 schedules support 16 or 32 lanes per block, and Q6 F32 schedules
share activation packets across paired output channels. Each retains separate
row accumulators before advancing K. Their private model-shaped leaves and
independent CPU references live in
[`kernel/ggml/linear/test`](../../../kernel/ggml/linear/test/), where named row
specializations execute both subgroup widths. The motifs carry no global
configuration or concrete target records.

The CDNA Q5 matrix schedule stages a 128-channel by 256-element weight panel
and a 64-row activation panel in 61.5 KiB of shared memory. Eight 64-lane
subgroups reuse those panels with integer matrix products, applying F32
affine coefficients after each 32-element group. Raw and channel8 inputs
share the same schedule. Concrete targets and the live row count remain
caller-owned; packed weights never become a persistent expanded tensor.

These are reusable Loom schedules, qualified for correctness through the
[`linear` kernels](../../../kernel/ggml/linear/). The native tests establish
packed-byte semantics, addressing, and numerical results; they do not establish
a throughput comparison against another implementation.

## Row-scaled F16 matrices with K-quant weights

The [64×64 projection](scaled_f16_matrix64.loom) takes F16 activation
rows and two F32 values per row, the packing scale and its inverse. Eight
wave32 subgroups contract each K64 panel in four K16 steps. Q4_K, Q5_K,
and Q6_K each reconstruct weights in F16 and accumulate in F32. The
fused Q4_K entry feeds the same activation fragment to its gate and up
products and writes SiLU(gate) × up. A tile whose packing scales are all
zero leaves the destination untouched.

The caller supplies whole 64-row and 64-channel tiles and K256 weight
records. The inverse packing scale restores each output row to its
original scale before publication or activation.

The [plain projection](scaled_f16_matrix64_store.loom) and the
[fused gate and up projection](scaled_f16_matrix64_gated.loom) both
request sixteen consecutive F16 weights by format, row byte origin, and
channel. A format provider owns the record layout and returns the values
in channel order. The Q4_K, Q5_K, and Q6_K entries round the product to F16
before adding the affine bias. A model whose decoder uses a single F16
rounding supplies a constant true for `contract_weights`. Both choices
specialize before kernel execution. The output view takes its alignment
from the caller.

A projection can also prefetch a packet before decoding it. The packet
contains the packed code words and their coefficients, so a K loop can
start the next weight read while the workgroup uses the current panel.
The same decoder serves immediate reads. Q4_K and Q5_K share their
scale/minimum header. Q6_K preserves its signed group scale and halfword
alignment at odd 210-byte records. Q8_0 uses the signed bytes and shared
F16 scale from either half of its 34-byte record.

### Prompt projections

A model selects the tile height, its GGML weight format, and its F16
rounding contract. The projection derives the row stride from the format.
For example, a plain 256-row Q6_K projection needs these three constants
in its launch body:

```mlir
%tile = index.constant 256 : index
%format = index.constant 14 : index
%contract = scalar.constant true : i1
template.apply<@ggml.linear.scaled_f16.store>(%tile, %format, %contract, %rows, %k, %channels, %input, %scales, %weights, %output) : (index, index, i1, index, index, index, buffer, buffer, buffer, buffer)
```

Link the [plain projection](scaled_f16_prefill_store.loom),
[SwiGLU](scaled_f16_prefill_swiglu.loom), or
[GeGLU](scaled_f16_prefill_geglu.loom) with the provider for the selected
weight format. Both gated projections take the up weights immediately after
the gate weights. The same activation fragment feeds both dot products. The
caller selects the gate specified by its checkpoint. All entries use 256
workitems in eight wave32 subgroups. The default grid maps workgroup X to
output channels and workgroup Y to prompt rows. A 64-row tile
produces 64 channels. The [128- and 256-row tiles](scaled_f16_wide.loom)
produce 128 plain channels or 64 fused channels.

A kernel with its own traversal calls `ggml.linear.scaled_f16.store.tile`
or `ggml.linear.scaled_f16.gated.tile`. Their first two operands identify
the logical row tile and output tile, counted from zero. The kernel supplies
each pair once. For example, passing workgroup X as the row tile and Y as
the output tile lets neighboring X groups reuse one weight panel across
different prompt rows. The activation and weight layouts are the same in
both orders.

Both wide heights advance by 64 input values. Each lane holds the next
compressed weight packet in registers while the workgroup contracts the
current panel. Each native activation fragment feeds four matrix products.
The launch supplies whole row and channel tiles and a K extent divisible
by both 64 and the weight record length. Whole tiles with zero packing
scales retain their previous output.

`ggml.linear.scaled_f16.geglu` stores the F32 product of tanh-GELU of the
gate and the up projection. `ggml.linear.scaled_f16.geglu_f16` rounds that
product to F16 at the fragment store. Its final buffer argument holds two
F32 values per row for the next projection. The first workgroup across
channels writes a unit scale and inverse for each live row, and zeros for
each padding row, including an entirely inactive tile. Both forms consume
the same packed weights and activations.

The [projection benchmark](../../../program/linear/scaled_f16_geglu_test.loom)
measures one Q8_0 GeGLU dispatch. Set `prefill_test.tile_rows` to 64, 128,
or 256 and `prefill_test.half_output=true` to select the F16 destination with
row scales. The F32 destination is the default. Each workload includes two
live tiles and one padding tile, and checks that the unused destination
keeps its initial values.

## Small Q5_K matrices with F32 storage

`q5_k_f16_small.loom` contracts a complete 16- or 32-row input bank against
64 output channels. F32 activations and reconstructed weights round to F16;
native matrix products accumulate and publish F32. Encoded K256 records and
their affine metadata are staged once, then reused across eight K32 slices
and every input row. Padded 40-half pitches keep fragment staging distinct
from packed weight storage. The final contraction barrier retires readers
before the encoded slab becomes a subgroup output transpose.

Physical rows, K/N, and channel interleaving are explicit caller facts. The
motif owns the subgroup partition for wave32 and wave64. Each staged K32
panel feeds two K16 matrix instructions on gfx9.4, gfx11, and gfx12, or one
K32 instruction on gfx12.5; the kernel leaf binds that native shape. A 16-row
bank needs 21,760 bytes of workgroup storage;
32 rows need 23,040. It chooses neither live request counts nor a model policy.
The concrete small-row kernels own zero-dispatch behavior and entry selection.

## Paired Q5_K matrices with F16 storage

`q5_k_f16_pair.loom` contracts two projections and publishes their SwiGLU
combination without intermediate global gate/up matrices. A 256-row by
128-channel output tile stages K64 activations and both weight panels in
64 KiB of workgroup memory. Encoded packets and their K256 headers are read
ahead for each K64 step. Reconstructed coefficients
round to F16, matrix products accumulate in F32, and the fused result rounds
once to F16. Raw and channel-eight records share this arithmetic.

The tile accepts explicit origins. The traversal uses a caller-bounded worker
grid and groups output panels to retain a useful weight working set. It visits
only live rows, masks partial tiles, and retires shared readers before reusing
storage. The concrete [paired kernel](../../../kernel/ggml/linear/q5_k_f16_pair.loom)
owns the count-buffer ABI, target binding, and capacity/budget calculation.
Each wave computes four row fragments when the tile has at most 128 live
rows, and eight for a larger tile. Capacities up to 128 specialize to the
smaller tile. A wider grid reads the live count and uses the same compact
path for a short final tile.
The wave32 layout selects a replicated K16 operand on gfx11 or one K8 packet
per half-wave on gfx12. Both layouts consume the same staged values and
publish F16 in the original row order.

## Full tiles from F32 activations and packed Q5_K or Q6_K weights

One workgroup projects 128 consecutive activation rows into a rectangle of an
F32 output matrix. Each pair of subgroups covers 16 columns. Eight subgroups
therefore write a 128 × 64 tile, and sixteen write a 128 × 128 tile. The caller
sets the one-dimensional workgroup size and supplies the allocated row count,
input and output channel counts, and the first row and column of the tile.

```loom
func.call @ggml_linear_q5_k_f16_full_tile(%rows, %inputs, %outputs, %first_row, %first_column, %input, %weights, %output) : (index, index, index, index, index, buffer, buffer, buffer)
```

Use `ggml_linear_q6_k_f16_full_tile` for Q6_K. Both read the original weights,
one contiguous row per output channel. Every 256 input channels occupy 176
bytes in Q5_K or 210 bytes in Q6_K. The input and output are dense row-major
F32 matrices. All three buffers are disjoint and the entire tile fits, including
any padded rows that the caller wants to compute. Vulkan cooperative stores
require a 16-byte-aligned destination and a row stride and first column that are
multiples of four F32 elements.

The workgroup reads each pair of quantization coefficients once per channel
and group, then reuses each decoded weight panel across all 128 rows. It rounds
weights and activations to F16 in workgroup memory. Four native F32 accumulator
fragments per subgroup survive the entire input reduction and store directly to
the destination. A 64-column tile uses 19 KiB of workgroup storage. The
[callable tile](qk_f16_full_tile.loom) leaves grid traversal and partial-tile
policy to its caller.

## Q6_K matrices with F16 storage

`q6_k_f16_matrix.loom` reuses a 256-row by 256-channel tile with K64 read-ahead
and the same permuted F16 staging as paired Q5. Raw six-bit weights round to
F16 at publication into shared memory; the dot accumulates in F32 and either
overwrites F32 output or adds into it. Activations arrive as F16, so conversion
placement is part of the producer contract. The existing F32 and integer-dot
schedules retain their distinct arithmetic and storage contracts.

The tile owns numerical work and the traversal groups eight channel tiles to
bound the active weight set. Explicit capacity and worker-budget facts retain
single-tile specialization while larger assignments reuse worker storage.
The same permuted panel supplies a full K16 operand per lane on gfx11 and a K8
operand per half-wave on gfx12. The accumulator layout determines which output
rows each lane publishes. The kernel samples the live count, and both tile tails
fit the original unpadded buffers.

## Small-row register panels with F32 storage

The Q4_K and Q6_K F32 panel motifs also provide four/eight-row banks. A
512-thread worker stages K1024 activations once for 64 Q4 or 48 Q6 output
channels. Decoded weights serve every row in registers. The Q4 schedule uses
XOR-rotated four-float packets and stored activation sums for its affine
correction; Q6 uses a padded 20-float pitch. Workgroup storage is 17/34 KiB for
Q4 and 20/40 KiB for Q6, depending on the row bank. All arithmetic remains F32.

The kernel entries fix the row bank while K, N, and the admitted worker budget
remain arguments. Workers traverse channel tiles, including exact-sized tails,
without expanding parameters or creating an activation carrier. This schedule
supplies a small-cohort alternative to matrix instructions whose larger row
tiles leave most lanes inactive. The sixteen-row Q6 schedule below retains its
different row reduction and thread geometry.

## Q6_K register panels with F32 storage

`q6_k_f32_panel.loom` shares a 512-element activation panel across 48 output
channels and retains decoded weight codes across 16 activation rows. A
256-thread worker uses 40 KiB of shared memory for activations and registers
for codes, scales, and row accumulators. Each K panel needs a publication
barrier and a retirement barrier; weight decoding and row contractions need
no intermediate shared-memory exchange. The row reduction distributes the
sixteen results across logical 32-lane groups using subgroup shuffles.

Inputs, products, and accumulation remain F32. The packed format accessors
supply exact six-bit codes and F32 scale pairs without rounding reconstructed
weights or creating an expanded weight tensor. This is a separate arithmetic
and reuse strategy from a matrix-instruction schedule, not a new quantization.

The tile entry accepts explicit row/channel origins. The traversal entry
assigns tiles to the caller's bounded worker grid and reuses each worker's
storage. Both overwrite and residual publication mask live rows and channels;
an odd final 256-element K block also masks missing activation and weight
reads. Buffers need no padding. The public
[`panel kernels`](../../../kernel/ggml/linear/q6_k_f32_panel.loom) own the
sampled-count ABI and worker budget, while a model owns selection between
this schedule and its other projection implementations.

## Routed gate and up projection

One 256-thread wave32 workgroup projects a 64-row tile for one expert onto
64 output channels. The gate and up banks each supply their GGUF format and
the byte distance between experts. For example, a Q4_K gate can share one
activation load and the same matrix loop with a Q6_K up projection. The
formats select the packed loads and F16 weight reconstruction during
specialization. Both products accumulate in F32.

The route directory supplies the expert and live row count per tile. Each
row's flattened route ID selects the input token and its inverse packing
scale. An active tile writes SiLU(gate) × up in routed row order, including
zeros for padding. A negative expert leaves the entire tile untouched.
The caller supplies the grid, routing, packet providers for the checkpoint
formats, and the target declarations that select the hardware's fragment
layout. [Matrix targets](../../../target/matrix.loom) · [Projection source](scaled_f16_matrix64_routed.loom) · [Executable example](../test/scaled_f16_routed_test.loom)

## Routed down projection

A wave32 workgroup of 256 threads projects 128 output columns for 1 to 128
assignments to one expert. An expert with no assignments has no tile. The caller passes the expert, the first output
column, and a view of route IDs. Each ID selects the same row in the input and
output matrices. A fixed-width record can expose its padding. A compact list
can end at its last live entry. Both use the original expert-major GGML bank.

The input channel count is a multiple of 64, the output channel count is a
multiple of 128, and each workgroup owns a disjoint set of output cells.
Allocate the byte extent from `ggml_routed_down_workspace` once per workgroup
with 16-byte alignment. Eight waves reuse each packed K64 weight panel across
the live rows, then reuse the same scratch for coalesced BF16 stores.

| Entry | Stored weights | Accumulation |
| --- | --- | --- |
| `ggml_routed_down_f16` | Q5_1 or Q8_0 | Reconstruct each coefficient in F16 and accumulate the matrix products in F32. |
| `ggml_routed_down_q8_bf16` | Q8_0 | Preserve BF16 activations and exact signed codes, then apply each K32 scale in F32. |

The Q8_0 file specifies the scale and signed codes. Both entries publish BF16,
and the placement of the scale can change the rounded result during
cancellation. Models own their route-list producers and the choice of grid.
The [C++ binding](routed_block_matrix.h) accepts the same bounded view.

## Q8_0 panels with BF16 storage

`q8_0_bf16_matrix.loom` retains a tile of F32 accumulator fragments for a
caller-owned epilogue. The caller chooses operand precision and staging depth
independently.

| Contract | Matrix operands | Scale application | Staging |
| --- | --- | --- | --- |
| `ggml.q8_0_bf16.contract` | Original BF16 inputs and exactly represented I8 codes | F32 FMA after each K32 dot | K32, 40-half pitch |
| `ggml.q8_0_bf16.contract_k64` | Original BF16 inputs and exactly represented I8 codes | F32 FMA after each K32 dot | K64, 72-half pitch |
| `ggml.q8_0_f16.contract` | Inputs and reconstructed coefficients rounded to F16 | Included in F16 coefficients | K32, 40-half pitch |
| `ggml.q8_0_f16.contract_k64` | Inputs and reconstructed coefficients rounded to F16 | Included in F16 coefficients | K64, 72-half pitch |

All four use F32 accumulation. Each K64 producer owns a complete 32-code record.
Two records share a pair of workgroup barriers. The BF16 variant retains two
F32 scales per column and visits only the actual records in an odd final pair.
Tile dimensions, the wave32 grid, read-ahead
depth, live input rows, and physical weight layout are caller facts. The motif
contains no workload threshold, model configuration, epoch-header decoder, or
global converted-weight allocation. Full panels reuse staged weights across
rows and staged inputs across columns; returned fragments can feed fused
operations before publication.

Raw interleaved records and prepared four-channel scale/code planes share the
same contraction. A byte origin and physical row stride select a submatrix of
a larger weight bank without copying it. Stream-major weight rows can supply
multiple feature panels to each wave for fused epilogues. These fragments use
the RDNA wave32 layout; a CDNA/wave64 contraction is a different implementation,
not an interchangeable target flag.

For a single 16×16 tile, `ggml.q8_0_bf16.wave_dot16_blocks` reads the original
34-byte GGML records directly into wave32 matrix operands. The caller passes
the number of K32 records per row, each lane's activation and weight origins,
its wave ordinal, and the number of waves sharing the reduction. Successive
records of the same wave are one wave count apart. The result has eight
FP32 accumulator elements per lane. This permits a tile to
span two weight tensors without repacking either one. The row path uses
`vector.dot2f` by default. A composition can specialize
`linear.bf16.grouped_dot` to false to multiply widened operands and sum
adjacent pairs on profiles with basic FP32 arithmetic.

For dense output, four subgroups share one X grid. A short panel reuses
one weight row across several input rows. A wave32 matrix tile splits the
K32 records round-robin among the four subgroups and combines their
partials before storing. `ggml_q8_0_project_rows_bf16` rounds each sum
once. `ggml_q8_0_project_rows_capped_f32` writes
`cap * tanh(sum / cap)` in FP32 for a positive cap. Both accept live row and
column counts, including an incomplete final tile. The caller chooses the
schedule and passes the original weights directly.

`ggml_q8_0_project_tile_bf16` writes one 16×16 tile. Its weight-row origin
and destination-column origin are independent, so neighboring column tiles
can read different weight matrices and still write into one dense output.
The caller provides 4 KiB of scratch for the four wave partials. A
workgroup producing one tile retires after writing the result. A caller
processing successive tiles synchronizes before reusing the scratch.

The independent [Q8 matrix suite](../../../kernel/ggml/linear/test/) owns tile,
wave, staging, stream, layout, tail, and numerical coverage. Model suites retain
only their distinct launch policy, preparation, and fused state/publication
contracts, reusing its scalar-byte oracle.
