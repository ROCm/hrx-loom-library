## About the model

[Qwen3.8 Flash-Next](https://huggingface.co/Qwen/Qwen3.8-Flash-Next) combines
36 recurrent layers and 12 sparse-attention layers. Its mixture-of-experts
blocks select ten of 512 experts plus a shared expert. This card describes the
48-layer composition using the original packed Unsloth UD-Q4_K_XL files,
with an optional BF16 image projector and a choice of Q8_0 MTP or BF16 DFlash2.

The composition includes native AMD RDNA providers for Loom's text service,
with source and bytecode program representations. Its source preset
can be fetched and served using the installed SDK, without building this
repository. For example, after installing the `hrx-loom` SDK with its `hf` extra:

```sh
loom-fetch https://raw.githubusercontent.com/ROCm/hrx-loom-library/main/model/Qwen/Qwen3.8-Flash-Next/model.json \
  --preset chat --output "$HOME/models/qwen3.8-flash-next"
loom-serve --model="$HOME/models/qwen3.8-flash-next/model.json" \
  --device=amdgpu://0
```

The source card selects the programs and orders the checkpoint shards; the
acquisition lock records checkpoint and tokenizer identities. Fetching resolves
the selected preset, copies editable programs, and reuses cached checkpoint
files; serving loads the resulting local card.
The source programs, numerical checks, and model service tests are available
in the [library model package](https://github.com/ROCm/hrx-loom-library/tree/main/model/Qwen/Qwen3.8-Flash-Next).

## Ordered checkpoint shards

The `ud-q4-k-xl` variant loads four files from the pinned
[Unsloth checkpoint directory](https://huggingface.co/unsloth/Qwen3.8-Flash-Next-GGUF/tree/766911a6b7369840a91dbcd95f9f997acaab6cd6/UD-Q4_K_XL)
into one `parameters.model` scope. Shard 00001 carries metadata; shards 00002
through 00004 carry tensor payloads. Their array order is intentional. The
file table below preserves each exact origin path while naming the installed
files `parameter/model-00001.gguf` through `parameter/model-00004.gguf`.

The tokenizer comes from the
[original training repository](https://huggingface.co/Qwen/Qwen3.8-Flash-Next/resolve/de4b8e4d43b917e7706784d8bb445c9af86a3540/tokenizer.json).
Only these four weight shards and the tokenizer are required for target-only
text execution. The presence of other files in the upstream repository does
not make them inputs to the text-only selection.

The base model uses the
[Qwen Community License 1.0](https://huggingface.co/Qwen/Qwen3.8-Flash-Next/blob/de4b8e4d43b917e7706784d8bb445c9af86a3540/LICENSE).
The quantized repository retains that model license.

## Image-conditioned chat

The `vision` and `vision-mtp` presets add the matching original
[`mmproj-BF16.gguf`](https://huggingface.co/unsloth/Qwen3.8-Flash-Next-GGUF/resolve/766911a6b7369840a91dbcd95f9f997acaab6cd6/mmproj-BF16.gguf)
in a separate `vision` parameter scope. Both source and bytecode
representations support target-only and speculative image and video input.
No offline weight conversion is required.

```sh
loom-fetch https://raw.githubusercontent.com/ROCm/hrx-loom-library/main/model/Qwen/Qwen3.8-Flash-Next/model.json \
  --preset vision-mtp --output "$HOME/models/qwen3.8-flash-next-vision"
loom-serve --model="$HOME/models/qwen3.8-flash-next-vision/model.json" \
  --device=amdgpu://0
```

Send an image as a data URL through the chat endpoint:

```python
import base64
import json
from pathlib import Path
from urllib.request import Request, urlopen

image = base64.b64encode(Path("photo.png").read_bytes()).decode("ascii")
body = {
    "model": "Qwen/Qwen3.8-Flash-Next",
    "messages": [{"role": "user", "content": [
        {"type": "image_url", "image_url": {"url": "data:image/png;base64," + image}},
        {"type": "text", "text": "Describe this image."},
    ]}],
    "enable_thinking": False,
    "max_tokens": 128,
}
request = Request("http://127.0.0.1:8080/v1/chat/completions",
                  data=json.dumps(body).encode(),
                  headers={"Content-Type": "application/json"})
print(json.load(urlopen(request)))
```

Up to 768 supplied images and frames may appear in a conversation, subject to
request and context budgets. Each compressed image is bounded to 64 MiB and
4096 pixels per dimension. Image processing aligns dimensions to 32 pixels
and defaults to at most 1024 image tokens; `max_image_tokens` can select 128
through 16384. Image tokens, chat text, and generated output share the selected
text context capacity. These vision presets start with the same
16,384-position context as `chat`.

Timestamped frames use the same endpoint and installed projector, following
[vLLM's pre-extracted JPEG sequence convention](https://docs.vllm.ai/en/latest/features/multimodal_inputs/#video-inputs).
For example, replace the image part above with frames sampled from a video:

```python
frames = [
    base64.b64encode(Path(path).read_bytes()).decode("ascii")
    for path in ["frame0.jpg", "frame1.jpg", "frame2.jpg"]
]
body["messages"][0]["content"] = [
    {"type": "video_url", "video_url": {
        "url": "data:video/jpeg;base64," + ",".join(frames)
    }},
    {"type": "text", "text": "Describe how the scene changes over time."},
]
body["media_io_kwargs"] = {"video": {
    "fps": 100,
    "frames_indices": [0, 75, 200],
    "num_frames": -1,
    "do_sample_frames": False,
}}
```

Each supplied JPEG's timestamp is its frame index divided by `fps`: 0, 0.75,
and 2 seconds here. Timing metadata applies to all videos in the request.
A clip has at least two frames with identical display dimensions; repeated
times and odd frame counts are supported. Sampling stays under the client's
control. `num_frames: -1` consumes all supplied frames within the model limits;
omitting it limits a clip to 32 frames. The server accepts this JPEG-sequence
subset, with no MP4/WebM decoder or remote video fetching.

The processor pairs successive frames using its original temporal weights and
places each pair at its mean timestamp. An odd final frame supplies both
planes without a second pixel allocation. Video resize uses the checkpoint's
whole-clip pixel budget, independently of `max_image_tokens`. Image/video
features, timestamp text, and generated output share the context budget.
When a prompt mixes media, explicit text labels such as "A still image:" and
"A video clip:" help the model associate questions with the intended input.

The projector uses 27 transformer blocks and produces 2560-wide F32 language
features from original BF16 matrix and F32 affine parameters. Its parameter
bank occupies 907,530,240 bytes. It activates on the first image or video
request and can release that storage independently of retained media-conditioned
conversations. Encoder workspace, uploaded pixels, and retained features
are separate from the parameter bank. Compatible frame pairs share linear and
feed-forward weight reads; attention remains local to each pair. Upload and
workspace capacity limit cohorts without forcing all frames into one
allocation. The text-only presets do not acquire the projector or prepare
image-specific stages.

## Optional multi-token prediction

`dflash2` and `vision-dflash2` use the [BF16 DFlash2 checkpoint](https://huggingface.co/incoai/Qwen3.8-Flash-Next-DFlash2/tree/a22a1744e85c17364dcc54a6a420af7135d4c7f6).
Its five layers attend to the mean of four target streams captured after
layers 5, 15, 25, 35, and 45 (zero-based). The block of up to seven
guesses shares the target vocabulary. The GPU verifies a prefix selected
by joint confidence. `dflash.confidence_percent` sets the minimum
confidence for another guess. Zero submits the entire reservation.
The draft adds about 1.12 GiB of weights, 20 KiB per pooled token, and
256 bytes per retained owner. The two presets reserve 2,048 tokens per
prefill epoch and allow longer prompts to span multiple epochs.

`ud-q4-k-xl-mtp` adds
[`mtp-Qwen3.8-Flash-Next-Q8_0.gguf`](https://huggingface.co/unsloth/Qwen3.8-Flash-Next-GGUF/resolve/766911a6b7369840a91dbcd95f9f997acaab6cd6/mtp-Qwen3.8-Flash-Next-Q8_0.gguf)
in the `draft` parameter scope. The predictor proposes up to seven tokens
recursively. The target verifies them under the request's sampling policy
and commits only the accepted prefix. The matching
embedding and vocabulary tensors can share target allocations. The source layout requires
2,775,621,632 additional parameter bytes for the remaining predictor tensors.

The `chat` preset uses the target alone. The `mtp` preset can verify seven
proposals after its pending token. With `mtp-continuation`, a matching suffix
can supply up to fifteen proposals from accepted history in one target pass.
The two device-fed epochs share a sixteen-output publication budget for each
request.

The predictor's vocabulary includes a 98,304-token prefix, all 33 checkpoint
control tokens, and up to 991 rare tokens learned from accepted request
history. An unknown anchor or two new misses within the last 32 accepted
tokens selects the full vocabulary. Proposals do not teach this history;
only accepted tokens do. The choice stays fixed through a recursive proposal
chain, and checkpoint forks retain the history with the request. The target
continues to score the full vocabulary when verifying proposals.

Greedy requests can also reuse a complete proposal tail from accepted token
history. The GPU searches repeated suffixes, copies only committed IDs, and
compacts the remaining requests into the neural predictor cohort. Target
verification applies to both sources. The ID history shares draft KV page
ownership, so retained forks and restored requests preserve it without a
separate host-side history cache. Sampled requests use neural proposals.

The same proposal and verification programs serve a single request and a
batch. Each request's span gives its position and reserved token count. As
requests finish drafting, the GPU packs the remaining requests together for
the next step. Two-epoch continuation queues its second proposal and
verification before the CPU receives acceptance feedback from the first.

## Capacity and memory

The canonical chat configuration starts with four resident rows,
16,384-position contexts, 32,768 pooled tokens, 16,384-token packed epochs,
four checkpoints, and a 256-token default generation limit. `long-context` starts with eight rows,
262,144-position contexts, 524,288 pooled tokens, and eight checkpoints.
`long-context-mtp` uses those capacities with a seven-proposal ceiling.
The context limit includes both input and output tokens.
Context capacity must be divisible by 64, an epoch holds at most 32,768 tokens,
and the composition requires pooled cache storage. Resident rows can grow
while the same prepared programs continue serving. Available cache space and
the token budget per packet bound how much work the service can admit.

By default, resident target parameters occupy approximately 76.86 GiB.
Adding MTP brings them to approximately 79.44 GiB. The 26.82 GiB packed PLE n-gram table
stays in the original checkpoint file. Missing rows are read asynchronously
into a bounded cache while independent model work runs; decoding uses the same
original quantized bytes. No checkpoint conversion or streaming flag is needed.

The packed row cache retains 90 MiB of payload and an 8 MiB directory. Live
spill and row mappings use 1,504 bytes per packed token; the reusable request
list uses 1,024 bytes per packed token plus its aligned count header. These
capacities depend on the prepared epoch size, not total context length or the
number of conversations. Request storage is CPU-cached host memory accessible
to the execution device. Cache data uses ordinary device placement.

The card rounds resident parameter estimates upward to 77 GiB for the target
and 80 GiB with MTP; vision presets include the on-demand projector and round
to 78 and 81 GiB. Those figures exclude the PLE cache, request storage, and all
other mutable storage. They do not infer a hardware fit or reserve memory.

Mutable storage is additional: 25,344 bytes per pooled KV token and
115,652,096 bytes per recurrent endpoint. MTP adds 44,032 bytes of carry per
retained owner, 2,116 bytes per pooled token, and a 1,024-byte working tail per
execution row. The retained carry includes 22,784 bytes for draft-vocabulary
membership and history. Allocation granularity, workspace, compiler,
tokenizer, and driver overhead are also additional, so no complete transient
peak is claimed.
Physical placement remains a serving decision; the shard array describes
parameter loading rather than a multi-server topology.

### Placing routed experts in RAM

On a device that can read host memory, add these settings to
`variants.<variant>.services.<service>.config` in the local card before
starting the server. For example, this keeps the last 44 target layers'
routed weights in RAM and retains 32 experts per layer on the GPU.

```json
{
  "flash_next.experts.host_layers": 44,
  "flash_next.experts.retained": 32
}
```

The GPU gathers missing experts in their original packed formats.
All layers share temporary space for active experts beyond the retention
quota. Dense weights, shared experts, and the predictor remain resident.
Set `retained` to zero for direct reads, which avoid the extra copy on
unified memory. The default `host_layers` of zero reserves no expert cache.

For a small GPU, also lower the preset's `execution.prefill_capacity`
(for example to 256). Longer prompts then consume several packets with
less workspace. The context limit is independent of the packet size.
