# Muse decoder programs

One [layer loop](layers.loom) owns the trained weights and activation lifetimes. It looks up the first input normalization, the weights for each of the 52 layers, and the final normalization directly from the GGUF parameter binding. Its inputs include absolute token positions and physical cache destinations. An inactive physical token row has a cleared active flag.

The [embedding kernel](embedding.loom) publishes the two initial activations. Each layer packs its normalized rows once for the [four attention projections](prompt_attention.loom). [Head preparation](prepare_heads.cxx) writes the layer's key and value planes in the caller's persistent cache. [Paged attention](paged_attention.loom) uses that resident's page table for both tiled spans and individual queries, and the [feed-forward command](feed_forward.loom) closes both residual paths. The [vocabulary transform](vocabulary.loom) scales and caps the final scores for sampling.

### Image patch features

The [patch command](vision_projection.loom) takes the patch grid as two device words, columns followed by rows. Each input row contains one normalized 14×14 RGB patch in channel-major order. The shared dense projection applies the checkpoint's F32 filter with F16 products and produces 1,536 F32 channels. The [position kernel](vision_patch.cxx) adds the learned 32×32 table at the current aspect ratio. The same command handles square and rectangular images. Its output is the input to the vision transformer's first normalization.
