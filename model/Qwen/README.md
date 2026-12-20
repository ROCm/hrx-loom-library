# Qwen models

Model identities follow the original [Qwen](https://huggingface.co/Qwen)
training repositories. Derived quantizations, draft checkpoints, projectors,
and hardware representations belong to variants of those base models.

[Qwen3.8-27B](Qwen3.8-27B/OVERVIEW.md) offers text and image-conditioned
chat. Its text presets can use MTP or DFlash2.
[Flash-Next](Qwen3.8-Flash-Next/OVERVIEW.md) adds routed experts and offers
MTP or DFlash2. [Qwen4 35B A3B](Qwen4-35B-A3B/OVERVIEW.md) offers FP8
experts with BF16 projections and optional expert paging, or mixed
UD-Q4_K_XL and UD-Q4_K_M weights. Its text presets optionally use DFlash2.

[Qwen3 Embedding](Qwen3-Embedding-0.6B/OVERVIEW.md) supplies an
NPU composition that loads the original BF16 checkpoint and converts projection
panels in device memory during model loading. Each package has source and
bytecode representations, plus numerical and service checks.
