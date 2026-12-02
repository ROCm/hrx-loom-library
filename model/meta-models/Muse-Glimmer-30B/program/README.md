# Muse decoder programs

One [layer loop](layers.loom) owns the trained weights and activation lifetimes. It looks up the first input normalization, the weights for each of the 52 layers, and the final normalization directly from the GGUF parameter binding. Its inputs include absolute token positions and physical cache destinations. An inactive physical token row has a cleared active flag.

The [embedding kernel](embedding.loom) publishes the two initial activations. Each layer packs its normalized rows once for the [four attention projections](prompt_attention.loom). [Head preparation](prepare_heads.cxx) writes the layer's key and value planes in the caller's persistent cache. [Paged attention](paged_attention.loom) uses that resident's page table for both tiled spans and individual queries, and the [feed-forward command](feed_forward.loom) closes both residual paths. The [vocabulary transform](vocabulary.loom) scales and caps the final scores for sampling.

### Image encoder

A still image starts with the codec's RGB or RGBA pixels, display orientation, and dimensions. The [grid selection](vision_input.cxx) chooses an aspect-preserving grid of 28-pixel cells within the image token budget. A 600×400 photo uses 21×14 cells, or 294 decoder positions. The [host planner](vision_pixels.loom) attaches the horizontal and vertical Lanczos coefficients to those pixels. The [device command](vision_image.loom) filters directly into normalized F16 patches and gives the encoder the live patch dimensions. Different image sizes share one prepared program.

The [patch command](vision_projection.loom) takes the patch grid as two device words, columns followed by rows. Each input row contains one normalized 14×14 RGB patch in channel-major order. The shared dense projection applies the checkpoint's F32 filter with F16 products and produces 1,536 F32 channels. The [position kernel](vision_patch.cxx) adds the learned 32×32 table at the current aspect ratio. The same command handles square and rectangular images. Its output is the input to the vision transformer's first normalization.

The encoder receives the projector's GGUF scope, the grid, the patches, and an output buffer. Its capacity counts merged image tokens. Persistent workgroups stride over the live patches, so frames of different aspect ratios share the command program. Each group of four transformer layers runs three 32×32-window attention layers and one full-image layer. The final layer also uses full-image attention. The feed-forward expansion and packed attention tiles reuse one scratch buffer across all 50 layers. [Encoder command](vision_encoder.loom)

The adapter gathers each 2×2 patch cell into one row with four adjacent spatial values per channel. Three trained matrices project that row from 6,144 to 4,096, then 4,096, then 6,656 channels. Each output row occupies one image position in the decoder. [Spatial merge](vision_rows.cxx)

With `muse.input.images` enabled, vocabulary IDs and projected rows can share a prefill. The epoch records the byte offset of each feature row in its token slot. The embedding kernel loads that row directly, applies the trained perception RMS, and publishes the first residual and attention input alongside the text rows. [Embedding kernel](embedding.loom)
