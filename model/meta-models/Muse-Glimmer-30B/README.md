# Muse Glimmer 30B

The decoder uses the Muse Glimmer GGUF with Q8_0 attention and Q4_K feed-forward weights. Its 52 layers repeat a group of three sliding-window attention layers with rotary positions and one global attention layer without rotary positions. Each attention result is gated before output projection. Each residual branch has its own learned post-normalization. [Publisher model](https://huggingface.co/meta-models/Muse-Glimmer-30B) · [GGUF checkpoint](https://huggingface.co/ggml-org/Muse-Glimmer-30B-GGUF)

The input stage uses the shared Q8_0 reader, row statistics, and embedding publication. It reads each selected vocabulary row once and produces the two inputs of the first block. The residual is the unweighted RMS normalization of the embedding. The attention input has a second RMS normalization and uses the learned gain from `blk.0.attn_norm.weight`. The number of live input rows is supplied at dispatch.

Build the linked bytecode with `bazel build //model/meta-models/Muse-Glimmer-30B:decoder`. The numerical checks under `//model/meta-models/Muse-Glimmer-30B/test/...` run without checkpoint files.
