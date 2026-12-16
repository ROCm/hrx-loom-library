# Linear contractions

These motifs contract activation rows with stored weight rows. They own the
loop geometry, accumulation, and reuse of weight packets, while representation
motifs own packed-byte interpretation. Launchable kernels supply workload facts,
grid geometry, and the target execution context.

The shared row-panel traversal assigns output columns to subgroups, reduces
their FP32 sums, and guards the last partial panel. A caller can publish BF16
residuals or soft-capped FP32 scores. GGML and dense BF16 projections use the
same row and column ordering. Both use the same BF16 pair arithmetic when
their operands are in BF16. A Vulkan composition widens the operands to FP32
and sums adjacent products. The RDNA composition selects grouped dot products.

For a projection with its own weight reader or launch grid, call
`projection_store_panel_bf16` with one FP32 partial per panel row on every
subgroup lane. The subgroup reduces one output column at a time. Lane zero
rounds each live sum once and stores it at `output[row * columns + column]`.
Pass the live row count even when the output reserves a larger capacity. An
incomplete final panel then leaves the reserved rows untouched. Flash-Next's
prepared Q8 weights and Inkling's split key/value banks both use this entry.

`linear_bf16_dot` contracts an even-width BF16 packet to one FP32 sum.
`linear_bf16_dot16` accepts a fixed sixteen-lane packet from a C++ reader.
Both reduce adjacent pairs first. A quantized reader can apply a block
scale to that FP32 sum or supply weights already scaled to BF16.

For dense BF16 weights, `linear::bf16::project<Width, Columns>` accepts
activation and weight pointers into row-major matrices. `Width` is a positive
multiple of 16. Each workgroup has four subgroups. For up to four live rows,
lanes reuse each eight-element weight packet across the panel. Larger panels
on wave32 matrix targets divide the reduction across the four waves and reuse
each weight fragment for up to 64 activation rows. Other targets use the
subgroup path throughout. The caller can select a larger cooperative tile
when its output footprint fills the machine.

The GGML family consumes block-quantized weights directly. Its vector schedules
preserve separate decode and four-row paths; the latter shares decoded packets
across all four activation rows. No expanded weight tensor is materialized.

## Routed expert panels

A mixture-of-experts router selects several experts per token. Its gate/up
and down projections can read each expert's weights once for a group of
those assignments. The [expert panel motif](expert_panels.loom) describes
the table they share. One I32 word gives the number of occupied panels.
Each panel contains the expert ID, a live count, and a fixed-width array of
token-choice IDs. Producers fill the unused tail of the array with zeros.
Consumers use the live count when publishing results. The two projections
see the same IDs even when one reads activations by token and the other
reads intermediate values by token-choice ID.

The width and the table's byte offset come from the caller. Flash-Next
uses wider panels for its matrix path. Inkling places its eight-assignment
panels after its per-expert row lists. Both projections borrow the route IDs
in place. The Flash-Next producer uses the same record base and stride to
index a two-dimensional view while adjacent lanes populate different panels.
The allocator can reserve the maximum before any router scores are available.
Given `R` assignments, `E` experts, and panel width `W`, let
`first = min(R, E)`. One assignment can start each of those first panels.
Each additional panel takes `W` more assignments. The maximum is
`first + (R - first) / W`, using integer division. Zero assignments need
just the count word.

## Rank-one projection updates

A rank-one LoRA adds `strength * B * (A · x)` to a projection. The
[workgroup implementation](lora.h) accepts the input and output widths,
choices per token, and the checkpoint's factor type. It accumulates in F32
and writes the updated BF16 projection in place. One workgroup computes the
coordinate once and shares it across output channels. Each lane visits its
columns in groups of four, keeping the loop body bounded as projection widths
grow. A partial final stripe uses only the lanes that own a column.

A dense projection passes `nullptr` for expert IDs and uses factor row zero. A routed
projection uses the selected expert ID for *both* factors. The activations
and outputs keep their token/choice ordering through the update, so routing
weights can be applied afterward. The caller supplies the active token
extent, the recorded launch bound, and the scale including alpha divided by
rank. The factor bank stays in its published dense or expert-major layout.
