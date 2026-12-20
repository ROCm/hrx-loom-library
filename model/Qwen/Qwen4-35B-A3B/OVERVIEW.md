## About the model

[Qwen4 35B A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) uses 40 layers
with recurrent and sparse attention. Each token selects eight of 256 routed
experts and one shared expert. This composition serves text with 16-bit KV,
streamed n-gram embeddings, and an optional GPU DFlash2 network.

The FP8 presets use the publisher's FP8 experts and BF16 projections. The
original BF16 checkpoint supplies the n-gram table and compatibility tokenizer.
Expert paging maps the banks in host RAM and retains a working set on the GPU.
The UD-Q4_K_XL and UD-Q4_K_M presets keep the original mixed GGUF
expert banks on the GPU. They use Q8_1 inputs for routed, vocabulary,
and short dense dots. The service configuration also accepts BF16 inputs.
The speculative presets prepare the original DFlash2 linear weights
as tiled 8-bit groups. Set `dflash.linear.q8=false` in the service
config to keep BF16 throughout the draft network.
The ordinary presets require no draft checkpoint. Speculative presets use the
same target and score its full vocabulary when verifying each proposal.

Reasoning defaults to high. Specify `enable_thinking=false` for direct answers.
The model supports function tools. Use the sampling fields in the API to
override the greedy preset defaults.
