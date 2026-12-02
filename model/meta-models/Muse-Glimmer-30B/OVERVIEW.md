## Muse Glimmer 30B chat

The `chat` preset serves the Q4_K_M checkpoint with its five-layer DFlash2 drafter on wave32 AMD RDNA GPUs. The `target` preset serves the same target weights on their own. Both accept streaming chat requests, expose the model’s reasoning and final answer separately, and can share physical attention pages across a retained conversation. [Target checkpoint](https://huggingface.co/ggml-org/Muse-Glimmer-30B-GGUF) · [DFlash2 checkpoint](https://huggingface.co/z-lab/Muse-Glimmer-30B-DFlash2-GGUF)

```sh
loom-fetch https://raw.githubusercontent.com/ROCm/hrx-loom-library/main/model/meta-models/Muse-Glimmer-30B/model.json \
  --preset chat --output "$HOME/models/muse-glimmer"
loom-serve --model="$HOME/models/muse-glimmer/model.json" --preset=chat --device=rdna
```

The chat service renders the publisher’s ATEM transcript, including reasoning, tool declarations, parallel calls, and tool results. A call to `weather.lookup` returns an OpenAI-compatible `tool_calls` entry. Send the entry’s `id` back in the tool message’s `tool_call_id` to continue the conversation. The parameter schema distinguishes a literal string such as `007` from a numeric argument.

For conversations with photos or sampled video, fetch and serve the `vision` preset. It adds the BF16 projector and uses the same trained drafter as `chat`. The `vision-target` preset uses the projector with the target decoder alone. The encoder runs when a request supplies pixels. A conversation can interleave several images, text, and tool results.

```json
{"role": "user", "content": [
  {"type": "image_url", "image_url": {"url": "data:image/png;base64,..."}},
  {"type": "text", "text": "Which instrument is the person holding?"}
]}
```

The image budget defaults to the publisher’s 4,096 visual tokens per still. A deployment can lower `muse.vision.image_tokens` to reduce encoder scratch and leave more context for text. Each pair of sampled video frames occupies up to 144 tokens and carries its timestamp. The fetcher reads only the temporal patch weights it needs from the publisher’s safetensors shard.

Chat defaults to high reasoning strength, temperature 1.0, top-p 0.95, and top-k 64. Requests can select `low`, `medium`, `high`, or `xhigh` with `reasoning_effort` and override each sampling setting independently. [Publisher’s inference settings](https://huggingface.co/meta-models/Muse-Glimmer-30B#best-practices)

The target runs the same program for a prompt, a single next token, or verification of several proposals. Each request keeps its own page map, history, and sampling settings. A second program proposes several tokens together using the trained five-layer network. The target scores the proposal in order and publishes the verified prefix plus its own next token. The model can combine these spans with ordinary prefill and token-reuse spans in the same epoch.

The archive contains relocatable Loom bytecode. Both package forms read the original GGUFs directly. The drafter reuses the target token embedding and vocabulary matrix. Its additional download contains only the draft weights.

The chat preset starts with four resident slots and admits more conversations as memory permits. With its 512-token prefill budget and seven trained proposals per anchor, at most 64 conversations can propose in one verification round. An application that serves up to sixteen sessions can bound the draft workspace further. Save this deployment beside the downloaded card and pass it to `loom-serve --model=serve-16.json --device=rdna`. [Deployment options](https://rocm.github.io/hrx-system/loom/serving/model-documents/#portable-model-cards)

```json
{
  "name": "muse-glimmer-30b",
  "model": {"path": "model.json", "preset": "chat"},
  "definition": {"kind": "text", "max_sessions": 16}
}
```
