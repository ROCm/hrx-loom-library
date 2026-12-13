# Sparse attention in packed Qwen epochs

[The row map](pages.loom) associates each packed token with its sequence, causal position, and physical KV page. [The epoch helpers](work.loom) distinguish committed spans from speculative tails. The service keeps the page map and published prefixes alive across dispatches.

The model supplies `@qsa.dimensions()` as an inline constant pair of hidden width and query head count. [The indexer](qsa_indexer.loom) projects and scores four-token panels. [Selection](qsa_selection.loom) preserves logical order. [Split attention](split.loom) partitions a short batch across workgroups. [Cohorts](qsa_cohorts.loom) let the [matrix reader](qsa_matrix.loom) share panels across adjacent queries. Both use the same [numerical motifs](../../../motif/attention/qsa/) and include the visible part of the final panel.

See the [layer schedule](../../../model/Qwen/Qwen3.8-Flash-Next/program/qsa_attention.loom) for parameter binding and the [model checks](../../../model/Qwen/Qwen3.8-Flash-Next/test/) for cache, ownership, and projection examples.
