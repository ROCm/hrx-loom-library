# Qwen4 checkpoint adapter

[config.loom](config.loom) describes the architecture, n-gram hashes, and native ordering of recurrent heads. [expert_storage.loom](expert_storage.loom) places whole expert projections in device memory or mapped host memory and sizes the optional device cache. [table.loom](table.loom) binds the BF16 embedding shards as file windows for each execution.

The [sparse decoder](../../../../program/text/qwen_sparse/) owns the KV and recurrent state layouts, cache policy for n-gram rows, and device-side expert routing.
