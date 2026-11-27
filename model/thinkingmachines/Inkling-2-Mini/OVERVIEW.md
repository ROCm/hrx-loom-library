## Inkling 2 Mini text chat

This package serves the mixed UD-Q4_K_XL target checkpoint. The default chat preset also loads the Q8_0 DSpark drafter. DSpark proposes tokens and the target verifies them with the request's sampler. The `target` preset runs the same target on its own and needs only the checkpoint and tokenizer. Replies support visible text, reasoning, and tool calls. [Original model](https://huggingface.co/thinkingmachines/Inkling-2-Mini) · [GGUF checkpoints](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF)

The GPU programs target wave32 AMD RDNA graphics. With the Loom SDK and its Hugging Face extra installed, these commands fetch the text package and start the service.

```sh
loom-fetch https://raw.githubusercontent.com/ROCm/hrx-loom-library/main/model/thinkingmachines/Inkling-2-Mini/model.json \
  --preset chat --output "$HOME/models/inkling-2-mini"
loom-serve --model="$HOME/models/inkling-2-mini/model.json" --device=rdna
```

| Preset | Attention history | Weights |
| --- | --- | --- |
| `chat` | BF16 | Target and drafter |
| `target` | BF16 | Target alone |
| `compact` | Compressed full-attention history | Same target and drafter |
| `lora` | BF16 | Same target and drafter plus an output adapter |

The BF16 preset favors generation quality. Compact history reduces the memory needed to keep long sessions live and can change their generated tokens. The LoRA variant fetches a separate 44 MB adapter and reuses the downloaded base checkpoint. Its strength is the model setting `inkling.lora.scale`, with a default of one.

The presets use the publisher’s defaults for chat. Requests sample at temperature 1.0 with high reasoning effort (0.9). Set `"reasoning_effort": "none"` on a request for effort zero. The other named settings are `minimal` (0.1), `low` (0.2), `medium` (0.7), and `xhigh` or `max` (0.99). The renderer also accepts a numeric effort from 0 to 0.99, including through `chat_template_kwargs`. [Chat template](https://huggingface.co/thinkingmachines/Inkling-2-Mini/blob/main/chat_template.jinja) · [Generation settings](https://huggingface.co/thinkingmachines/Inkling-2-Mini/blob/main/generation_config.json)

Clients can send instructions with either the OpenAI `developer` or `system` role. Both produce Inkling’s `<|message_system|>` header at the message’s position in the conversation.

The deployment tokenizer preserves Inkling’s message markers in the decoded stream so the service can distinguish reasoning, visible text, and function calls. The original model, quantized weights, deployment tokenizer, and optional adapter are distributed under Apache-2.0. [Tokenizer](https://huggingface.co/loom-fun/unsloth-Inkling-2-Mini-loom/blob/9b1eedd839ec3d648031f81256fd5fcdd4cf6c10/tokenizer.json)
