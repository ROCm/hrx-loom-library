# Linear contractions

These motifs contract activation rows with stored weight rows. They own the
loop geometry, accumulation, and reuse of weight packets, while representation
motifs own packed-byte interpretation. Launchable kernels supply workload facts,
grid geometry, and the target execution context.

[BF16 matrix tiles](bf16_matrix.loom) share activation and weight
panels across many output rows and columns. The caller supplies the
live row count and tile coordinates. Partial tiles leave inactive output
storage untouched.

[Expert routing](../tensor/expert_routes.loom) and optional
[paging](../tensor/expert_cache.loom) choose a physical slot.
[Four-route cohorts](expert_cohort.loom) scatter BF16 results
in the original selection order.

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
