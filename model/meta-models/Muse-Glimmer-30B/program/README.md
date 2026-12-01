# Muse decoder programs

The [embedding kernel](embedding.loom) owns the order of the two input normalizations. The [prompt command](prompt_attention.loom) owns the lifetime of the resulting activation panel. One FP16 panel and its per-row scale pair feed query, key, value, and gate, with a separate destination and checkpoint binding for each projection. A decoder layer can reuse the projection command with its own packed input and weights.
