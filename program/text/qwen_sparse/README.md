# Sparse Qwen decoder

[Preparation](prepare.loom) and the device programs share [one allocation layout](layout.loom). The model supplies the depth, head counts, and layout of the checkpoint. The service supplies live sequence and token counts.

[The row map](pages.loom) associates each packed token with its sequence, causal position, and physical KV page. [The epoch helpers](work.loom) distinguish committed spans from speculative tails. The service keeps the page map and published prefixes alive across dispatches.

The model supplies `@qsa.dimensions()` as an inline constant pair of hidden width and query head count. [The indexer](qsa_indexer.loom) projects and scores four-token panels. [Selection](qsa_selection.loom) preserves logical order. [Split attention](split.loom) partitions a short batch across workgroups. [Cohorts](qsa_cohorts.loom) let the [matrix reader](qsa_matrix.loom) share panels across adjacent queries. Both use the same [numerical motifs](../../../motif/attention/qsa/) and include the visible part of the final panel.

[Recurrent layers](gdn.loom) keep a private writer for each span. The checkpoint selects the key head corresponding to each value head. [Routing](routing.loom) and [expert placement](expert_cache.loom) preserve the order of token contributions when an expert moves from mapped host memory to a device slot.

The [n-gram controller](ple_control.loom) can overlap file reads with the first layer. The [cache](ple_cache.loom) retains rows in the source encoding. [Lookup](ple_cache_lookup.loom) decodes selected rows and the [consumer](ple_consumer.loom) advances convolution history.

See the [layer schedule](../../../model/Qwen/Qwen3.8-Flash-Next/program/qsa_attention.loom) for parameter binding and the [model checks](../../../model/Qwen/Qwen3.8-Flash-Next/test/) for cache, ownership, and projection examples.
