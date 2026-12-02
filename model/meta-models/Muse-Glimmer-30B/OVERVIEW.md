## Muse Glimmer 30B text chat

The `chat` preset serves the Q4_K_M checkpoint with its five-layer DFlash2 drafter on wave32 AMD RDNA GPUs. The `target` preset serves the same target weights on their own. Both accept streaming chat requests, expose the model’s reasoning and final answer separately, and can share physical attention pages across a retained conversation. [Target checkpoint](https://huggingface.co/ggml-org/Muse-Glimmer-30B-GGUF) · [DFlash2 checkpoint](https://huggingface.co/z-lab/Muse-Glimmer-30B-DFlash2-GGUF)

```sh
loom-fetch https://raw.githubusercontent.com/ROCm/hrx-loom-library/main/model/meta-models/Muse-Glimmer-30B/model.json \
  --preset chat --output "$HOME/models/muse-glimmer"
loom-serve --model="$HOME/models/muse-glimmer/model.json" --preset=chat --device=rdna
```

The chat service renders the publisher’s ATEM transcript, including reasoning, tool declarations, parallel calls, and tool results. A call to `weather.lookup` returns an OpenAI-compatible `tool_calls` entry. Send the entry’s `id` back in the tool message’s `tool_call_id` to continue the conversation. The parameter schema distinguishes a literal string such as `007` from a numeric argument.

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
