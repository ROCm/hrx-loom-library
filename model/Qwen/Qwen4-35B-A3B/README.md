# Qwen4-35B-A3B

The [checkpoint adapter](program/) binds Qwen's FP8 expert weights and original BF16 n-gram table to the [sparse Qwen decoder](../../../program/text/qwen_sparse/). [Storage tests](test/) exercise the same planner used for serving.
