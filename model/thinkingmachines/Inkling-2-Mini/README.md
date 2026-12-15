# Inkling 2 Mini

The [model overview](OVERVIEW.md) covers installation and preset selection. The
[card](model.json) and [asset lock](model.json.lock) select the target,
tokenizer, and any drafter or adapter in the preset. Source and relocatable-bytecode releases use
the same checkpoints and service interfaces.

```sh
bazel build --output_groups=model_release \
  //model/thinkingmachines/Inkling-2-Mini:source \
  //model/thinkingmachines/Inkling-2-Mini:archive
bazel test --config=asan --config=amdgpu \
  //model/thinkingmachines/Inkling-2-Mini/test/...
```

The unsuffixed targets pair Unsloth’s UD-Q4_K_XL GGUF with DSpark and BF16
attention history. The `_compact` targets compress the shared pages and the
`_lora` targets bind the adapter. For a checkpoint comparison, `_target`
and `_original` each generate with a single checkpoint and BF16 history.
The former binds the GGUF and the latter binds the publisher's original
safetensors. Their source and archive forms share the decoder, routing,
and sampler. The `model_release` output group writes
each self-contained card, lock, and program set to a `<target>.release/`
directory. `loom-fetch` takes that directory's `model.json` and acquires the
selected weights. The catalog presets load source directly from the
library checkout.

The [pixel projector](program/vision_projector.loom) accepts RGB8 and straight-alpha RGBA8 images with all eight EXIF orientations. It uses one visual token per 40 × 40 display cell, rounding each dimension up independently. Its 256-token workspace fits a 640 × 640 square or a 1,280 × 320 panorama. A 641 × 639 image needs 272 tokens after padding and exceeds that budget. Each image in a conversation can have a different shape. The same command runs all 23 encoder layers for landscape, portrait, and square images. Qwen and Inkling share the tiled matrix products and display-pixel addressing. Inkling supplies its trained patch projection, gray checkerboard for transparency, and merge in groups of four patches. Each group produces one 2,304-channel row.

A pixel-capable registration enables `inkling.input.images`. Each row then carries either a vocabulary ID or the byte offset of its projected features in the device input. If another request accepts fewer speculative tokens, its neighbors carry their image rows with them during compaction. The catalog presets above serve text. The [image checks](test/README.md#image-conditioned-conversations) exercise the projected rows and image-enabled chat.

Inkling's text decoder owns 24 sets of layer weights. The six-layer prelude
runs once, the twelve-layer core runs three times, and the six-layer coda
runs once. Each of the 48 visits owns its own attention and convolution
history. DSpark shares the target's input embedding and vocabulary
projection. [Publisher configuration](https://huggingface.co/thinkingmachines/Inkling-2-Mini/blob/ed40e7da625f594fc9c4990f5f66be24873c22d7/config.json)

The attention output and vocabulary scorer take their weight encoding from the
checkpoint. The GGUF stores these matrices as Q8_0, and the publisher stores
them as BF16. Both feed the same residual update and token selection. Attention
rounds its 2,304 output channels to BF16. Vocabulary scoring keeps 200,058
logits in FP32 and applies the model’s soft cap of 30 before sampling.
The expert router also reads the checkpoint’s stored precision, BF16 in the
publisher file and FP32 in the GGUF. Both use the same bias, top-eight selection,
and mixture weighting.

When speculation is enabled, the target supplies four rows to DSpark, taken after visits
5, 23, and 41 (counting from one) and after final normalization. The draft
head mixes those rows into three attention inputs and one recurrent state.
The library's verifier compares its proposed tokens with the target's draws
and tells the model how many rows to commit. [Draft history command](program/capture_draft_history.loom)
and [speculative decoder guide](../../../docs/model-authoring.md#add-a-speculative-decoder).

Within a visit, attention and routed experts each filter their projected
channels across four token positions. The first tokens of a continuation
read earlier positions from the session's committed ring. Later tokens read
their request's preceding rows directly from the current batch. At a six-layer
boundary attention starts a fresh residual. The experts add to that FP32
residual, then publish BF16 input for the next visit.

The [decoder and chat programs](program/) and their [checks](test/) build
independently. Inkling represents one assistant reply as an optional reasoning
message followed by its visible text and a turn delimiter. Returning both
`reasoning_content` and `content` in the next request lets the service reuse
a saved conversation. After a completed turn, the saved state already supplies
the sampled stop token. The chat program consumes its textual marker before
tokenizing the continuation.

The [output policy](program/chat_output.cxx) reads the [publisher's token
IDs](program/chat_tokens.h). After a model header, a thinking or text token
opens that channel. A function name instead leaves the header at the start
of the [tool parser's suffix](program/chat_tools.cxx). The invocation and
end tokens bound its JSON, so a quoted `<|end_message|>` assembled from
ordinary tokens stays inside the argument.

The text service renders OpenAI function declarations into Inkling’s tool
declaration message. One assistant turn can contain reasoning, visible text,
and several named function calls. A tool result can identify its call by ID
alone. The formatter resolves the function name within that request, including
when results arrive in a different order. Streaming keeps invocation arguments
out of the visible answer and emits complete calls through the native
`tool_calls` field.

Full-attention history uses BF16 by default. To retain more long conversations
on the same device, set `"inkling.attention.history.compact": true` in the
model variant’s service `config` before loading it. Compact history can change
the generated tokens. History precision and speculation are independent settings.
Including the drafter, the shared pages use 36,864 bytes per retained token
in BF16 and 20,608 in compact mode. For 262,144 independently retained positions,
that is 9 GiB or 5.03 GiB, respectively. Target-only decoding saves another
4,096 bytes per retained position, or 1 GiB at 262,144 positions. Sessions that share a prefix also share
its pages within a model instance.

For long continuations, requests can share attention reads from a saved
conversation. Once per epoch, the program compares the physical page IDs in
the active requests' page tables. Prompt attention groups up to four
16-query bands when this saves a tile and every required page matches.
Verification can share a shorter prefix ending at the first differing page.
Each request handles its own recent tokens and learned position bias.

A short follow-up can have few queries and thousands of pages to read.
In that case, several workgroups process disjoint ranges of page pairs for
the same queries. Their softmax partials use spare rows in the prompt
workspace. The workgroup processing the recent tokens combines the partials
using their maxima before it normalizes the result.
