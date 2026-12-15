## Inkling 2 Mini text chat

This package serves Inkling from either the publisher’s original safetensors or Unsloth’s UD-Q4_K_XL GGUF. The default chat preset pairs the GGUF with the Q8_0 DSpark drafter. DSpark proposes tokens and the target verifies them with the request's sampler. Replies support visible text, reasoning, and tool calls. [Original model](https://huggingface.co/thinkingmachines/Inkling-2-Mini) · [GGUF checkpoints](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF)

The GPU programs target wave32 AMD RDNA graphics. With the Loom SDK and its Hugging Face extra installed, these commands fetch the text package and start the service.

```sh
loom-fetch https://raw.githubusercontent.com/ROCm/hrx-loom-library/main/model/thinkingmachines/Inkling-2-Mini/model.json \
  --preset chat --output "$HOME/models/inkling-2-mini"
loom-serve --model="$HOME/models/inkling-2-mini/model.json" --device=rdna
```

| Preset | Attention history | Weights |
| --- | --- | --- |
| `chat` | BF16 | Target and drafter |
| `target` | BF16 | UD-Q4_K_XL target alone |
| `original` | BF16 | Publisher safetensors target alone |
| `compact` | Compressed full-attention history | Same target and drafter |
| `lora` | BF16 | Same target and drafter plus an output adapter |

To compare checkpoint quality, use `target` and `original` with the same request settings. Both fetch one target checkpoint and the same tokenizer, run the same 48 decoder visits, and retain BF16 attention history. The publisher stores its expert weights in NVFP4 and MXFP8. BF16 in the table describes the attention cache.

Compact history reduces the memory needed to keep long sessions live and can change their generated tokens. The LoRA variant fetches a separate 44 MB adapter and reuses the downloaded GGUF. Its strength is the model setting `inkling.lora.scale`, with a default of one.

The presets use the publisher’s defaults for chat. Requests sample at temperature 1.0 with high reasoning effort (0.9). Set `"reasoning_effort": "none"` on a request for effort zero. The other named settings are `minimal` (0.1), `low` (0.2), `medium` (0.7), and `xhigh` or `max` (0.99). The renderer also accepts a numeric effort from 0 to 0.99, including through `chat_template_kwargs`. [Chat template](https://huggingface.co/thinkingmachines/Inkling-2-Mini/blob/main/chat_template.jinja) · [Generation settings](https://huggingface.co/thinkingmachines/Inkling-2-Mini/blob/main/generation_config.json)

Clients can send instructions with either the OpenAI `developer` or `system` role. Both produce Inkling’s `<|message_system|>` header at the message’s position in the conversation.

All presets use the [publisher’s tokenizer](https://huggingface.co/thinkingmachines/Inkling-2-Mini/blob/c9d028302cd0f035fdf8e7e91f089a4ce94d2195/tokenizer.json). The chat program uses special token IDs to separate reasoning, visible text, and function calls. An answer can quote the same markers as ordinary text. The original model, quantized weights, tokenizer, and optional adapter are distributed under Apache-2.0.
