# Qwen3.8 vision algorithms

These motifs own the shared vision encoder's arithmetic and storage contracts.
The shared encoder stage supplies the ten common launches. Dense and Flash-Next
bind their original weights, final feature width, and attention schedule.
The tiled products consume F16 or BF16 matrices directly from the checkpoint.

Linear and feed-forward work shares panels across rows and output channels;
attention retains each image or temporal pair's own rotary coordinates and
softmax. Caller-supplied head cohorts and byte origins support sequential
workspace reuse or concurrent disjoint banks without changing the arithmetic.
The query and key paths share the 2×2 patch ordering and the frequencies for
their 18 vertical and 18 horizontal rotary pairs. Inkling has its own raster
order and class token. All three encoders use the same F32 pair rotation.

Both Qwen models and Inkling use the same wave32 matrix layout. RDNA 3 lanes
read sixteen half-width values and publish alternating rows. RDNA 4 lanes
read eight and publish consecutive rows. Patch tails, rotary positions, and
attention masks use the same logical image row as a full matrix store.

Command composition and service admission use the same workspace query.
Private intermediates follow dispatch lifetimes, while feature output belongs
to its eventual consumer. A sufficiently wide final feature allocation can
hold an earlier residual bank until the merger publishes the result. Model
preparation owns that lifetime; the workspace query owns its size and alignment.

The [shared text program](../../../program/text/qwen3_8/) owns media policy,
geometry, CPU coefficient planning, and the service packet. These motifs own
device filtering and learned encoder computation. Their [independent checks](test/)
need neither checkpoints nor a server and cover both model precisions once.
[Component authoring](../../../docs/component-authoring.md) explains the common
build and test workflow.
