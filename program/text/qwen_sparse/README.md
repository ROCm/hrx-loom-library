# Sparse Qwen decoder

[Preparation](prepare.loom) and the device programs share [one allocation layout](layout.loom). The model supplies the depth, head counts, and layout of the checkpoint. The service supplies live sequence and token counts.

[The row map](pages.loom) associates each packed token with its sequence, causal position, and physical KV page. [The epoch helpers](work.loom) distinguish committed spans from speculative tails. The service keeps the page map and published prefixes alive across dispatches.

[The sparse attention schedule](qsa_epoch.loom) can append keys independently of evaluating queries. A model supplies `@qsa.dimensions()` for hidden width and query head count. Its `@qsa.project.*` templates bind the checkpoint matrices and return typed normalization scales. [The indexer](qsa_indexer.loom) projects and scores four-token panels. [Selection](qsa_selection.loom) preserves logical order. [Split attention](split.loom) partitions a short batch across workgroups. [Cohorts](qsa_cohorts.loom) let the [matrix reader](qsa_matrix.loom) share panels across adjacent queries. Both use the same [numerical motifs](../../../motif/attention/qsa/) and include the visible part of the final panel.

[Recurrent layers](gdn.loom) keep a private writer for each span. The checkpoint selects the key head corresponding to each value head. [Routing](routing.loom) and [expert placement](expert_cache.loom) preserve the order of token contributions when an expert moves from mapped host memory to a device slot.

The [n-gram controller](ple_control.loom) can overlap file reads with the first layer. The [cache](ple_cache.loom) retains rows in the source encoding. [Lookup](ple_cache_lookup.loom) decodes selected rows and the [consumer](ple_consumer.loom) advances convolution history.

[The layer loop](decode.loom) composes the [file-backed stages](ple_epoch.loom) with checkpoint-specific projections. `@qwen_sparse.decode.*` templates bind parameters before command planning. [Token input](embedding.loom), [residual mixing](hyperconnection.loom), and [vocabulary selection](vocabulary.loom) retain the checkpoint’s precision at each publication.

During DFlash2 verification, [feature capture](dflash_features.loom) saves five BF16 activation rows at each original packet position. The checkpoint selects the layer boundaries and residual representation. [Warm](dflash.loom) appends K/V only for accepted positions. Proposal uses the same target embedding and vocabulary, private masked positions, and the [shared selector](../dflash/). The GPU reduces the next verification packet to useful guesses before routing experts. The target remains responsible for sampling and acceptance.

See [Flash-Next](../../../model/Qwen/Qwen3.8-Flash-Next/program/epoch.loom) for a decoder with a selected-row final layer and [Qwen4](../../../model/Qwen/Qwen4-35B-A3B/program/projection.loom) for native floating weights.
