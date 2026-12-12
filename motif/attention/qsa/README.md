# Qwen sparse attention

The model scores complete four-token panels and owns the cache, query tiling, and launches. [Selection](selection.loom) is the workgroup operation between scoring and attention. It accepts one score row and produces ordered logical panel IDs. The same selection works across head counts and cache layouts. The attention reader handles the partially visible causal panel separately.

[The selection test](test/selection_test.loom) spans the full million-token address range. [Flash-Next](../../../model/Qwen/Qwen3.8-Flash-Next/program/kernel/qsa_selection.loom) shows how a worker reuses the selector for successive packed queries.
