# Qwen4-35B-A3B

The [checkpoint adapter](program/) binds Qwen's original dense projections and BF16 n-gram table to the [sparse Qwen decoder](../../../program/text/qwen_sparse/).

The [expert storage plan](program/expert_storage.loom) selects resident or DRAM-backed experts. By default the [routed projections](program/experts.loom) use the native FP8 banks. To use the Q8_0 experts from UD-Q8_K_XL, add its first GGUF shard to the model parameters and set `qwen4.experts.q8_0` to `true`. The other parameters still come from the original checkpoints.

The [tests](test/) cover storage geometry and numerical behavior across both encodings.
