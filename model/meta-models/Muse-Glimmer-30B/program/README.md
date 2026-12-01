# Muse decoder programs

One [layer loop](layers.loom) owns the trained weights and activation lifetimes. It looks up the first input normalization, the weights for each of the 52 layers, and the final normalization directly from the GGUF parameter binding. Its inputs include absolute token positions and physical cache destinations. An inactive physical token row has a cleared active flag.

The [embedding kernel](embedding.loom) publishes the two initial activations. Each layer packs its normalized rows once for the [four attention projections](prompt_attention.loom). [Head preparation](prepare_heads.cxx) writes the layer's key and value planes in the caller's persistent cache. [Paged attention](paged_attention.loom) uses that resident's page table for both tiled spans and individual queries, and the [feed-forward command](feed_forward.loom) closes both residual paths. The [vocabulary transform](vocabulary.loom) scales and caps the final scores for sampling.
