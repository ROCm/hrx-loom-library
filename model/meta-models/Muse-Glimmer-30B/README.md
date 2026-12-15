# Muse Glimmer 30B

The [user overview](OVERVIEW.md) describes the chat presets. Build the source and bytecode packages with `bazel build //model/meta-models/Muse-Glimmer-30B:source //model/meta-models/Muse-Glimmer-30B:archive`. Each package contains the service programs and a card that selects its tokenizer and checkpoints.

The [output policy](program/chat_output.cxx) uses the publisher’s `<|message|>` token to finish reading the recipient. A message to `self` carries reasoning, a message to `user` carries the answer, and a named tool passes its entire frame to the [ATEM parser](program/atem.cxx). The parser uses the `<|eom|>` and `<|start|>` tokens to separate calls. The same spellings written as ordinary text can appear in a response or a tool argument.

The decoder uses the Muse Glimmer GGUF with Q8_0 attention and Q4_K feed-forward weights. Its 52 layers repeat a group of three sliding-window attention layers with rotary positions and one global attention layer without rotary positions. Each attention result is gated before output projection. Each residual branch has its own learned post-normalization. [Publisher model](https://huggingface.co/meta-models/Muse-Glimmer-30B) · [GGUF checkpoint](https://huggingface.co/ggml-org/Muse-Glimmer-30B-GGUF)

The `muse_layers` command takes packed token IDs, a resident page directory, a persistent KV pool, and the GGUF parameter binding. One layer loop selects each weight by its checkpoint name and layer index, runs the local or global attention policy, and leaves normalized rows for the vocabulary projection. The caller owns the cache and can use different resident and page assignments on successive executions. [Decoder command](program/layers.loom)

The `archive_vision` and `source_vision` targets add an on-demand image service to the same decoder. Chat preparation plans the ATEM framing once per request, then expands each image or timestamped video group at its position in the message. The encoder and renderer share the token budget and grid calculation. The decoder substitutes the projected features at those positions, so text containing a literal visual marker still reads the ordinary vocabulary embedding. [Chat policy](program/chat.loom) · [Media rendering](program/chat_media.cxx) · [Vision encoder](program/vision_encoder.loom)

The trained DFlash2 encoder takes the raw residual **entering** target layers 2, 14, 26, 38, and 50. `muse_layers_with_features` writes those five vectors into one 33,280-channel row per live token. `muse_dflash_encode` projects each row through the draft checkpoint’s Q4_K `fc.weight` and applies its learned RMS normalization. A target-only caller uses `muse_layers`, which specializes away all five publications. [Draft features](program/draft_features.loom)

The input stage uses the shared Q8_0 reader, row statistics, and embedding publication. It reads each selected vocabulary row once and produces the two inputs of the first block. The residual is the unweighted RMS normalization of the embedding. The attention input has a second RMS normalization and uses the learned gain from `blk.0.attn_norm.weight`. The number of live input rows is supplied at dispatch.

The command gathers the live tokens while the shared worklist classifier groups the queries. Every layer packs its normalized rows once and gives the same panel to four concurrent GGUF matrix projections. Query and gate each produce 32 heads. Key and value each produce two. The parameter bindings can point directly at each layer’s Q8_0 tensors. [Prompt commands](program/prompt_attention.loom) · [Library matrix command](../../../program/linear/scaled_f16_store.loom)

The caller chooses scratch capacity when preparing the command and supplies the live row count and its round-up to 64 in device buffers at execution. Only live token IDs are read. Padded projection rows are zero and rows beyond the rounded count are untouched. Short decode and verification cohorts reuse packed activations across eight rows. The same prepared command dispatches its 64-, 128-, or 256-row matrix kernel according to the live schedule and output width. An empty cohort launches zero workgroups.

`muse_prepare_heads` uses the same live row count as the embedding and launches one workgroup per token. It applies the layer's learned RMS gain to each query and key. Sliding layers also rotate adjacent channel pairs using a phase table shared across the layers of the prompt. Global layers skip this read. Each token writes its key and value directly into its assigned physical slot in the two F16 cache planes. [Head preparation](program/prepare_heads.cxx)

Queries from a contiguous resident span use the library's 16-position matrix attention. Independent rows use its single-query paged reduction. The two launches write disjoint output rows and share the same cache layout. The decoder reads the GPU-produced worklist counts together before the layer loop. [Attention dispatches](program/paged_attention.loom)

Given gated attention, `muse_prompt_finish_block` projects it back to the hidden width and runs the dense feed-forward network. Both branches update the residual in place and produce the normalized input for the next matrix multiply. Each update uses the branch's learned post-normalization with epsilon `1e-8`, then the next input's learned normalization with epsilon `1e-5`. The Q8_0 output projection, paired Q4_K gate/up projection with SwiGLU, and Q4_K down projection come from the library. [Block composition](program/feed_forward.loom) · [Residual update](program/residual.loom)

The output head uses the final learned RMS gain, the Q8_0 vocabulary matrix, and the checkpoint's scale and cap. A raw dot product `d` becomes `20 * tanh(0.1961161345243454 * d / 20)` before sampling. This preserves the ranking of distinct unsaturated logits while changing the probabilities a temperature sampler sees. [Vocabulary scores](program/vocabulary.loom)

The complete decoder carries logical 16 × 16 matrix fragments across attention
tiles. Their source carrier contains `256 / subgroup_size` values per lane, so
32- and 64-lane subgroups use different cohort schedules without selecting a
backend. Native AMD lowering expands those logical values into its physical
register layout, while SPIR-V lowering retains opaque cooperative matrices.
The paged-attention oracle and the independent embedding, head-preparation,
residual-update, and vocabulary checks exercise both lowering paths.

Build the linked bytecode with `bazel build //model/meta-models/Muse-Glimmer-30B:decoder`. The numerical checks under `//model/meta-models/Muse-Glimmer-30B/test/...` run without checkpoint files.
