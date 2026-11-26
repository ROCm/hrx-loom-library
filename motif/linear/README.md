# Linear contractions

These motifs contract activation rows with stored weight rows. They own the
loop geometry, accumulation, and reuse of weight packets, while representation
motifs own packed-byte interpretation. Launchable kernels supply workload facts,
grid geometry, and the target execution context.

For dense BF16 weights, `projection_bf16_panel_dot` reuses each eight-element
weight packet across a small group of activation rows. It returns one F32
partial per row per lane. The caller owns subgroup reduction, output rounding,
and the decision to use a cooperative matrix tile for larger packets.

Dense BF16 and GGML share the same pair accumulation. The RDNA composition
uses grouped dot products. Basic Vulkan shaders widen the operands to FP32
and sum adjacent products.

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
