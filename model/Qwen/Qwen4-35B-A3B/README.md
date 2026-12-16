# Qwen4-35B-A3B

The [checkpoint adapter](program/) binds Qwen's original dense projections and BF16 n-gram table to the [sparse Qwen decoder](../../../program/text/qwen_sparse/).

## Serve the text model

The [card](model.json) selects the checkpoint scopes and execution settings.
The [lock](model.json.lock) pins the tokenizer and shard contents. The
compatibility tokenizer comes from the original Qwen checkpoint.

| Preset | Expert placement | GPU draft depth |
| --- | --- | ---: |
| `chat` | Resident FP8 | 0 |
| `fp8-dflash2` | Resident FP8 | Up to 7 |
| `fp8-paged` | Host FP8 with a GPU cache | 0 |
| `fp8-paged-dflash2` | Host FP8 with a GPU cache | Up to 7 |

For a 32 GiB GPU, fetch the paged preset from the library root.
Use a Loom SDK with support for device-visible host parameters
and token-based chat output.

```sh
loom-fetch model/Qwen/Qwen4-35B-A3B/model.json \
  --preset fp8-paged-dflash2 --output "$HOME/models/qwen4"
loom-serve --model="$HOME/models/qwen4/model.json" \
  --device=amdgpu://0 --memory_bytes=30gib --pool_backing=elastic
```

A machine with room for the entire target can use `fp8-dflash2`
and a larger memory budget. The presets admit eight sessions, with
an 8,192-token context limit per session. The elastic pool backs
live state as requests progress. Memory pressure depends on actual
context lengths and the expert cache. Cross-request prefix and
session caches are disabled.

Reasoning defaults to high. Choose `low`, `high`, `xhigh`, or `off`
with `reasoning_effort`. Use `enable_thinking=false` to request a
direct answer. The sampling defaults are greedy. Each active session
tracks its own speculative prefix and verifies proposals against
the full target vocabulary. The kernels use 16-bit KV throughout.

The DFlash2 presets score the first 65,536 ordinary IDs and all 33
eligible special IDs for proposals. Set `qwen4.draft.leading_tokens`
to 248044 in the service configuration to include every ordinary token.
The candidate selector receives the original token IDs in either case.
A smaller set can reduce acceptance on text outside that vocabulary.

## Storage and execution

The [expert storage plan](program/expert_storage.loom) selects resident or DRAM-backed experts. By default the [routed projections](program/experts.loom) use the native FP8 banks. To use the Q8_0 experts from UD-Q8_K_XL, add its first GGUF shard to the model parameters and set `qwen4.experts.q8_0` to `true`. The other parameters still come from the original checkpoints.

For layers placed in host memory with `qwen4.experts.host_layers`, `qwen4.experts.retained` controls how many experts per layer stay on the device between requests. Zero reads the weights directly. With caching enabled, the command borrows [temporary storage](program/experts.loom) for any additional experts it can route to.

The [n-gram cache](../../../program/text/qwen_sparse/ple_cache_layout.loom) retains BF16 rows across requests. Set `qwen_sparse.ple.cache_rows` in the service config to trade device memory for fewer file reads. The [model configuration](program/config.loom) gives the default and valid sizes.

The [tests](test/) cover storage geometry and numerical behavior across both encodings.

## Check the composition

```sh
python dev.py test --target=//model/Qwen/Qwen4-35B-A3B/test/... -- --config=amdgpu
bazel build //model/Qwen/Qwen4-35B-A3B:source_fp8_dflash2 \
  //model/Qwen/Qwen4-35B-A3B:archive_fp8_paged_dflash2
```

Every preset supports source and compiled provider packages. The
targets for `chat` are `:source` and `:archive`. The other targets
append the preset name with underscores in place of hyphens. The
build assembles the programs without downloading checkpoint bytes.
