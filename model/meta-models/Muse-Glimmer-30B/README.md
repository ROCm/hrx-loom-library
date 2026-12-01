# Muse Glimmer 30B

The decoder uses the Muse Glimmer GGUF with Q8_0 attention and Q4_K feed-forward weights. Its 52 layers repeat a group of three sliding-window attention layers with rotary positions and one global attention layer without rotary positions. Each attention result is gated before output projection. Each residual branch has its own learned post-normalization. [Publisher model](https://huggingface.co/meta-models/Muse-Glimmer-30B) · [GGUF checkpoint](https://huggingface.co/ggml-org/Muse-Glimmer-30B-GGUF)

The input stage uses the shared Q8_0 reader, row statistics, and embedding publication. It reads each selected vocabulary row once and produces the two inputs of the first block. The residual is the unweighted RMS normalization of the embedding. The attention input has a second RMS normalization and uses the learned gain from `blk.0.attn_norm.weight`. The number of live input rows is supplied at dispatch.

`muse_prompt_begin` gathers the live tokens, packs their normalized rows once, and gives the same packed panel to four concurrent GGUF matrix projections. Query and gate each produce 32 heads. Key and value each produce two. The parameter bindings can point directly at each layer’s Q8_0 tensors. [Prompt commands](program/prompt_attention.loom) · [Library matrix command](../../../program/linear/scaled_f16_store.loom)

The caller chooses scratch capacity when preparing the command and supplies the live row count and its round-up to 64 in device buffers at execution. The same prepared command handles empty, partial, and full panels. Only live token IDs are read. Padded projection rows are zero and rows beyond the rounded count are untouched.

`muse_prepare_heads` consumes the three projected Q/K/V tensors. It applies the layer's learned RMS gain to each query and key. Sliding layers also rotate adjacent channel pairs using a phase table shared across the layers of the prompt. Global layers skip this read. Each token writes its key and value directly into its assigned physical slot in the two F16 cache planes. [Head preparation](program/prepare_heads.cxx)

Build the linked bytecode with `bazel build //model/meta-models/Muse-Glimmer-30B:decoder`. The numerical checks under `//model/meta-models/Muse-Glimmer-30B/test/...` run without checkpoint files.
