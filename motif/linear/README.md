# Linear contractions

These motifs contract activation rows with stored weight rows. They own the
loop geometry, accumulation, and reuse of weight packets, while representation
motifs own packed-byte interpretation. Launchable kernels supply workload facts,
grid geometry, and the target execution context.

[BF16 matrix tiles](bf16_matrix.loom) share activation and weight
panels across many output rows and columns. The caller supplies the
live row count and tile coordinates. Partial tiles leave inactive output
storage untouched.

[Floating expert projections](floating_expert.loom) consume a physical bank
slot and up to four activation rows. Original BF16 and block-scaled E4M3
weights use the same [BF16 packet reduction](bf16_block.loom) as [signed Q8_0
coefficients](ggml/q8_0_bf16_dot.loom). [Expert routing](../tensor/expert_routes.loom) and optional
[paging](../tensor/expert_cache.loom) own the choice of slot. Both floating
and GGML projections use [four-route cohorts](expert_cohort.loom) to bound
the table by the logical expert count, read a physical slot, and scatter
BF16 results in the original selection order.

[Expert matrix tiles](expert_matrix.loom) share each packed weight
panel across a larger row group. A checkpoint provider supplies codes,
scales, and optional biases. Gate/up fusion and down projection preserve
the same routing order as the small-cohort path.

[Four-stream mixing](stream_mix.loom) fuses a low-rank projection,
sigmoid gates, and a weighted residual mean. Native BF16 and packed
Q8_0 panels share the tile and gate transpose.

The GGML family consumes block-quantized weights directly. Its vector schedules
preserve separate decode and four-row paths; the latter shares decoded packets
across all four activation rows. No expanded weight tensor is materialized.
