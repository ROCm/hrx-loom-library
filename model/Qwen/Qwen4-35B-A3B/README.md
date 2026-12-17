# Qwen4-35B-A3B

The [checkpoint adapter](program/) binds Qwen's native FP8/BF16 and the two mixed GGUF recipes to the [sparse Qwen decoder](../../../program/text/qwen_sparse/).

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
| `q4-k-xl` | Resident UD-Q4_K_XL | 0 |
| `q4-k-xl-dflash2` | Resident UD-Q4_K_XL | Up to 7 |
| `q4-k-m` | Resident UD-Q4_K_M | 0 |
| `q4-k-m-dflash2` | Resident UD-Q4_K_M | Up to 7 |

Every preset requires a Loom SDK that supports token-based chat output and
exports `prepare.host_parameter`. The runtime resolves imports in the
shared preparation program before it selects expert placement. Only
paged FP8 allocates expert banks in device-visible host RAM.

For a 32 GiB GPU, fetch a paged FP8 or resident GGUF preset from the library root.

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

### Run from source

Use this path to try a matching pair of library and runtime revisions.
It builds `loom-serve` from a sibling `hrx-system` checkout and uses
the local model card. See the [source build prerequisites](../../../docs/development.md#select-a-compiler).
The fetch command uses `uv` to provide the Hugging Face client.

Run from the library root. This example budgets 30 GiB on one AMD GPU.
The locked downloads total 34.5 GiB. Allow additional disk space for
the build and any separate copies in the download cache.

```sh
HRX=$(cd ../hrx-system && pwd)
MODEL="$HOME/models/qwen4-xl-dflash2"
python3 dev.py setup --hrx-source="$HRX"

PYTHONPATH="$HRX/loom/py" uv run --no-project --with 'huggingface_hub>=2.2,<3' \
  python -m loom.model.fetch_main model/Qwen/Qwen4-35B-A3B/model.json \
  --preset q4-k-xl-dflash2 --output "$MODEL"

bazelisk run --config=opt --config=amdgpu @loom_sdk//:loom-serve -- \
  --model="$MODEL/model.json" --device=amdgpu://0 \
  --memory_bytes=30gib --pool_backing=elastic --listen=127.0.0.1:8080
```

From another terminal, check that the model can answer a chat request.

```sh
curl -fsS http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"Qwen/Qwen4-35B-A3B","enable_thinking":false,"max_tokens":32,
       "messages":[{"role":"user","content":"What is 17 * 8 + 6? Reply with only the number."}]}'
```

The expected answer in `choices[0].message.content` is `142`.
To switch presets, fetch the chosen preset into its own directory and
point `--model` there. Use the same server build for every preset.

### Sampling and tool calls

For thinking turns, [Qwen recommends](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8#best-practices)
setting `temperature` to `1.0`, `top_p` to `0.95`, and `top_k` to `20`.
These request fields and `seed` also work with DFlash2. This program
does not apply presence, frequency, or repetition penalties.

An agent can [keep polling a background job](https://github.com/QwenLM/Qwen4/issues/16)
even with those sampling settings. When the caller knows the next turn
only needs to report status or answer from a completed lookup, keep
the tool catalog and set `"tool_choice": "none"` on that request.
The target sampler excludes the token that opens a tool call. Omit
the setting when work resumes. A completion notification can name
the next step the user requested.

The caller still owns tool authorization and progress tracking. Check
the tool name, arguments, and result before repeating a call. A turn
without tool calls can still give a wrong answer or run out of tokens.

### GPU drafting

In the fetched `model.json`, the preset names a variant. Its settings
are under `variants[variant].services.chat.config`. In DFlash2 presets,
`dflash.confidence_percent` defaults to 16. Each request keeps at least
one guess when drafting and can verify a longer prefix if its cumulative
confidence meets the threshold. Zero disables confidence trimming.

The DFlash2 presets load the original RadixArk BF16 checkpoint. With
`dflash.linear.q8=true`, loading quantizes the draft linear weights to
signed bytes with one F16 scale per 32 coefficients. Codebooks, norms,
and convolution bases stay in BF16. Each wave dequantizes a tile for
BF16 matrix operations. Eight waves share the reduction. Set this
option to `false` in the selected service config to use the original
BF16 weights and reduction. This choice affects proposal accuracy and
speed. The verifier uses the same target weights in both modes.

The DFlash2 presets score the first 65,536 ordinary IDs and all 33
eligible special IDs for proposals. Set `qwen4.draft.leading_tokens`
to 248044 in the service configuration to include every ordinary token.
The candidate selector receives the original token IDs in either case.
A smaller set can reduce acceptance on text outside that vocabulary.

DFlash2 uses the selected target's token embeddings and output head.
Changing the target recipe can change both the proposals and their
acceptance. Compare the time per verification round and the tokens
emitted per round when interpreting speculative decode rates.

## Checkpoints and arithmetic

The GGUF presets fetch both shards of the selected
[Unsloth checkpoint](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF).
The model consumes the original encoded weight groups. A checkpoint
recipe fixes the tensor names, strides, recurrent head order, and token
tables. A new revision with a different tensor directory requires its
own verified layout.

| Recipe | Input tokens | Output head | Routed gate and up | Routed down | N-gram rows |
| --- | --- | --- | --- | --- | --- |
| Native FP8 | BF16 | BF16 | E4M3FN | E4M3FN | BF16 |
| UD-Q4_K_XL | IQ4_NL | Q6_K | Q4_K, Q5_K | Q5_K, Q6_K | IQ4_NL |
| UD-Q4_K_M | Q5_K | Q8_0 | IQ4_XS, Q4_K, Q5_K | Q5_K, Q6_K | IQ4_NL |

During loading, the GPU groups 16 consecutive Q8_0 blocks of each
dense projection into a panel of F16 scales followed by signed codes.
Every bit is copied unchanged. Short projections and matrix prefill read
the same panels. This leaves the expert and output head layouts intact
and keeps the dense weights at their original size.

The GGUF presets set `qwen4.activations.q8_1` to `true`. Short
dense projections, recurrent gates, routed experts, and vocabulary
dots quantize input rows in groups of 32. Set this option to `false`
in the selected service config for BF16 inputs. This changes the
arithmetic and can change the output. Matrix prefill keeps BF16 inputs
for the wide dense projections. Different packet shapes can change
rounding and greedy choices.

## Storage and execution

The [expert storage plan](program/expert_storage.loom) selects resident or DRAM-backed experts. By default the [routed projections](program/experts.loom) use the native FP8 banks. To use the Q8_0 experts from UD-Q8_K_XL, add its first GGUF shard to the model parameters and set `qwen4.experts.q8_0` to `true`. The other parameters still come from the original checkpoints.

For layers placed in host memory with `qwen4.experts.host_layers`, `qwen4.experts.retained` controls how many experts per layer stay on the device between requests. Zero reads the weights directly. With caching enabled, the command borrows [temporary storage](program/experts.loom) for any additional experts it can route to.

The [n-gram cache](../../../program/text/qwen_sparse/ple_cache_layout.loom) retains rows in their checkpoint format across requests. Set `qwen_sparse.ple.cache_rows` in the service config to trade device memory for fewer file reads. The [model configuration](program/config.loom) gives the default and valid sizes.

The [tests](test/) cover storage geometry and numerical behavior across the checkpoint recipes.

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
The [manual service tests](test/README.md#full-model-checks) run each
built package against the assets of a provisioned preset.
