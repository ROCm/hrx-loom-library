# Qwen4-35B-A3B

The [checkpoint adapter](program/) binds Qwen's original dense projections and BF16 n-gram table to the [sparse Qwen decoder](../../../program/text/qwen_sparse/).

The [expert storage plan](program/expert_storage.loom) selects resident or DRAM-backed experts. By default the [routed projections](program/experts.loom) use the native FP8 banks. To use the Q8_0 experts from UD-Q8_K_XL, add its first GGUF shard to the model parameters and set `qwen4.experts.q8_0` to `true`. The other parameters still come from the original checkpoints.

For layers placed in host memory with `qwen4.experts.host_layers`, `qwen4.experts.retained` controls how many experts per layer stay on the device between requests. Zero reads the weights directly. With caching enabled, the command borrows [temporary storage](program/experts.loom) for any additional experts it can route to.

The [n-gram cache](../../../program/text/qwen_sparse/ple_cache_layout.loom) retains BF16 rows across requests. Set `qwen_sparse.ple.cache_rows` in the service config to trade device memory for fewer file reads. The [model configuration](program/config.loom) gives the default and valid sizes.

The [tests](test/) cover storage geometry and numerical behavior across both encodings.
