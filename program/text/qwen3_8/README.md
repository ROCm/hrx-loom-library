# Qwen3.8 text-service policy

The dense Qwen3.8 and Flash-Next compositions share chat framing, sampling
options, and queued text execution. The providers expose Loom's text-service
v2 exports; each composing model supplies `text_model_name_v2`, its tokenizer,
preparation, and numerical stages. The program chooses no physical device and
contains no checkpoint paths.

## Service ownership

The host service updates [resident origins](../resident_storage.loom) on ownership changes
and calls three providers around each queued epoch.
Their boundary is storage ownership and completion, independent of the model's
proposal algorithm or numerical stages.

| Provider | Inputs and ownership | Result |
| --- | --- | --- |
| `encode` | Host plans and retained host packet storage. `text_encode_epoch_v2` packs the first and continuation cohorts. | Borrowed, exact upload ranges. The caller retains their backing until transfer completion. |
| `epoch` | Prepared stage IDs and retained device bindings. `text_step_v2` submits an isolated step; `text_epoch_v2` composes proposal, verification, and accepted-state catch-up for one or two cohorts. | Work completion. Feedback transfer has its own completion and can overlap catch-up. |
| `publish` | Immutable completed feedback banks, their original host plans, and caller-owned progress arrays. `text_publish_epoch_v2` resolves continuation owner tags. | Consumed/output counts, accepted tokens, source positions, and actual proposal counts in original-request order. |

```text
host plans --encode--> retained host packets --uploads--> device stages
                                                           |
                                             verification / acceptance
                                                /                  \
                                       feedback transfer       draft catch-up
                                                \                  /
                                          caller joins completion
                                                    |
                                                 publish
                                                    |
                                            request progress
```

Encoding and publication contain no runner calls. Execution does not encode
host packets or interpret neural-network weights. The native caller owns
admission and lifetime joins; `speculation` selects the prepared proposal and
verifier pair from source-owned policy. Composing models include all three
providers explicitly. Each provider's existing service export signatures remain
the linking contract.

`publish.cxx` implements publication using the shared
[`EpochPublication`](../publication.h) argument record. The importer flattens its
members into the native publication signature, so existing Loom callers and tests consume
the same ABI. Feedback origins and packed counts remain calls to the shared
Qwen feedback motif. The provider imports once into bytecode; source publications
carry its declared header, while bytecode publications omit compiler-only inputs.

## Chat and retained history

`chat.loom` consumes the native service's request records and its
JSON, tokenizer, input-validation, and tool host imports. It owns the ChatML
framing, optional reasoning block, XML tool syntax, media markers, and sampling
packet. Generated text becomes reusable retained history only when canonical
history preserves the exact emitted bytes. Partial reasoning and tool markers
remain withheld during streaming and are resolved at completion. Returned
buffers have VM ownership; request-local scalar state remains opaque to the
service caller.

Dense and Flash use the common [tagged response reader](../output.loom) with an empty separator. This preserves every answer byte preceding `<tool_call>`, including newlines. The Qwen history renderer supplies its own blank line when placing tools after an answer in a later prompt.

Both cards render prior function calls with a single newline between calls and require literal ASCII identifiers for the function and its parameters. A string parameter is decoded into the prompt. A nested object or array keeps its compact JSON spelling so client whitespace changes preserve the checkpoint prefix. [XML history writer](../tool_xml.loom)

Clients compacting a conversation can count its full Qwen prompt even when
it exceeds the deployment's execution window. The reported positions include
ChatML framing, tools, and image or video features. A text-only measurement
streams through the tokenizer with fixed ID scratch. When media markers are
present, the source also checks their actual token IDs and produces the same
projection spans as generation. Generation continues to enforce the window
before admitting the request.

Completion receives the native stop cause. A token-limit stop omits an unfinished
XML tool call while preserving preceding complete calls, content, and reasoning;
it remains a `length` completion. Malformed framing still fails, including at a
token limit. Canonical history excludes the unfinished call, so its mismatch
with the generated bytes prevents retained device-state reuse.

The model has one leading instruction envelope. Chat requests may spell that
role `system` or `developer`; both render the same Qwen system tokens. A second
instruction message or one after user/assistant history is rejected, since the
checkpoint template has no corresponding role or priority boundary.

`reasoning_effort` selects the checkpoint's trained prompt policy. `none`
closes the thinking prefix, `low` requests brief reasoning, `medium` opens
thinking without an extra instruction, and `xhigh` requests careful reasoning.
The client aliases `minimal`, `high`, and `max` select `low`, `xhigh`, and
`xhigh`, respectively. With only `enable_thinking` set, true selects `xhigh`
and false selects `none`. Explicit effort and enable/disable controls must agree.

When the request omits both controls, ordinary Qwen chat selects `none`.
The Flash-Next coding preset sets `qwen38.chat.publisher_defaults` and selects
`xhigh`. The `text_chat_reasoning_v2` export advertises the four trained
levels and the selected preset's default for model discovery. Prompt
rendering and input-token counting use that same selection.

`preserve_thinking` defaults to true and skips the history scan. Setting it to
false removes thinking envelopes from completed exchanges while keeping them
in the current tool cycle, even when reasoning is off for the next response.
An ordinary user message starts a new cycle. A user message enclosed in
`<tool_response>…</tool_response>` continues the current cycle.

The scan reads ordinary strings and literal wrapper boundaries directly from
the request. A JSON escape can spell any delimiter character or surrounding
whitespace, so ambiguous boundaries are checked after decoding. Ordered
content parts can split a delimiter. The scan joins their visible text and
media markers while leaving image payloads in the original request.

`chat_template_kwargs` consumes the same three controls. Top-level, nested,
and repeated values must agree after effort alias resolution; member order
never overrides an explicit preference. Unused keywords do not affect the
template. The policy checks the types and values of controls it consumes.

Nullable request controls inherit the omission defaults. This includes
`enable_thinking`, `reasoning_effort`, `preserve_thinking`, and
`chat_template_kwargs`: a null control does not conflict with an explicit
top-level or nested value. A null `model_options` leaves the image budget at its
default.

Sampling consumes `temperature`, `top_p`, `top_k`, and `seed`. Ordinary chat
defaults to greedy decoding. With `qwen38.chat.publisher_defaults` enabled,
thinking uses temperature 1.0, top-p 0.95, and top-k 20. Instruct mode uses
0.7, 0.8, and 20. A deployment default overrides the corresponding profile
field, and an explicit request value overrides both. A null request field
inherits. The request nonce supplies the seed when both levels omit it.
Duplicate sampling fields and out-of-range values fail at admission.

The sampler accepts the neutral values for `min_p` (0), `presence_penalty` (0),
`frequency_penalty` (0), and `repetition_penalty` (1). Other values receive a
diagnostic before generation. The Qwen policy ignores the `stop` and
`response_format` compatibility fields. [HTTP request compatibility](https://rocm.github.io/hrx-system/loom/serving/http-profiles/#request-compatibility)

Tool declarations are prompt data, not an execution allowlist. The string
`tool_choice: "none"` suppresses the tool token through the model's sampling
packet without changing retained history. The policy does not validate tool
permissions or argument schemas, and named or required choices do not imply a
constrained-generation guarantee. Generated calls are translated for the client
to interpret and execute.

Queued execution separates packed cohort position, resident row, source
position, and first-cohort policy identity. Preparation owns the retained
control allocation; packet encoding returns only live upload ranges. Resident
growth preserves stage handles and existing sampling policies without deriving
packet capacity from the resident count.

Preparation receives explicit token and span storage budgets. Token capacity
sizes input packets. Span capacity sizes feedback and fixes its two bank
offsets. Live counts determine the records written and
consumed. The queued bank packs owner tags immediately after its live records,
so the host can download the admitted request bound without another count
readback. Unused feedback requires no initialization and is never consumed.

Model preparation can reserve an eight-byte-aligned payload in that same
control allocation. `qwen38.control_context` supplies its origin and the prepared
packet capacity; the model defines the payload's contents, such as source and
stage identities used by its target provider. Growth moves these facts and the
speculation catalog past the enlarged policy directory, preserves existing
policies, and leaves newly admitted policies empty. A zero-byte payload keeps
the ordinary layout. This adds no device allocation or runtime-side model schema.

Qwen preparation describes device allocations in its allocation table. It passes the byte ranges for control, attention, input tokens, and progress to the shared resident storage writer. The native materializer creates the device allocations and views. [Resident storage](../resident_storage.loom)

Runner imports enqueue target, proposal, verification, catch-up, and feedback
work. Completion edges determine when mutable work has retired and when
immutable feedback may be published. Continuations preserve their first-cohort
owner while compacting live rows. Neither policy transforms nor packet writers
wait for a device or infer ownership from buffer contents.

The shared epoch gets its target, proposal, catch-up, verification, and
continuation command IDs from the model's `qwen38.epoch.stages`. Flash-Next
uses the submitted token count to choose its dot-product or general suffix.
The same file-request and layer-zero programs serve both. The
controller calls `qwen38.epoch.target` after proposal and before feedback and
predictor catch-up. `epoch_dispatch.loom` supplies the ordinary single-command target
and verifier paths. A model-specific provider can split that target computation
around asynchronous input readiness while retaining the shared packet encoding,
speculation selection, feedback, and continuation policy. The returned completion
must cover target outputs and accepted-state publication.

Each verified epoch brackets proposal and target execution with three ordered
queue-clock captures. The samples share the normal feedback banks and retire
before publication, so observing them adds no host wait or separate readback.
The shared feedback header also carries the work actually executed: neural
inputs per proposal step, verification-width counts, known inputs, context
extent, logical causal query/key pairs, and selected executable capacities.
Lookup-satisfied rows contribute no neural work, and the parallel drafter
reports one block-processing step. These counts describe logical work rather
than measured memory traffic. Raw ticks use the runner's clock frequency and
valid-bit width.

Acceptance follows each span's actual anchor-plus-draft length within the
compiled verification ceiling. Different spans can therefore stop drafting at
different widths without reading unused candidate slots. The completed
publication callback receives the model's retained control state alongside
both immutable feedback banks. Measurements do not themselves change proposal
selection.

`speculation.loom` lets each model choose a shorter proposal chain from the
submitted work. Flash-Next registers widths and uses the same proposal and
verifier programs at each width. Dense DFlash can also register a paired
proposal and verifier for a width. The configured depth bounds the reservation.
The controller inspects the host plan, compacts proposing spans, and records
the same choice for both queued packets. An ordinary decode beside proposing
peers keeps its one-token span. Prefill, media, and supplied candidates use the
ordinary model phases. The policy occupies 48 host bytes per model and survives
resident growth.

`chat_media.loom` plans and renders ordered images and timestamped video frames.
Native inspection supplies decoded dimensions, source ranges, and finite,
nondecreasing timestamps; source selects temporal pairs, geometry, marker ranges,
and token counts. Each video pair emits its mean timestamp to one decimal place
with nearest-even rounding, followed by its video feature tokens. An odd tail
aliases its final frame instead of duplicating pixels. Requests may contain up
to 768 images/frames within the existing compressed-byte and context budgets.
The HTTP boundary accepts vLLM-compatible `video_url` JPEG sequences and
`media_io_kwargs.video` timing. Explicit frame sampling is preserved; container
decoding is not a dependency.

`media.loom` fills eight-word mixed-input records and tracks compressed spatial
positions. Each projection's extent comes from the prepared source geometry
and native invocation packet, independently of resident session capacity.
Compaction preserves feature offsets into the original immutable packet.
`vision_geometry.loom` evaluates smart resize on the integer grid of 32-pixel
merged patches. Images use the requested token budget; videos use the checkpoint's
whole-clip pixel budget, raw frame count for scaling, and nearest-even temporal
alignment for the area threshold. Short-axis expansion can produce a 6,400-pixel
output axis without increasing the 4,096-pixel source decode limit. Linking chat
policy alone does not supply an encoder.

The image-service providers share the native multi-plane packet and completion
protocol. `vision_pixels.loom` constructs antialiased bicubic axis plans for each
distinct RGB/RGBA plane and preserves its orientation. `vision_stages.loom` binds
height, width, plane count, and cohort size to the composing model's
`qwen38_vision_projector` command. The prepare host owns stage compilation and
reuse. `vision_prepare.loom` binds the `vision` parameter scope through the
model's `weights.loom` placement policy and returns exact service ceilings.
Preparation reads the component name and feature width from the same checkpoint
provider that the device command uses. That width travels in the component state
to forecasting and batch planning.

A model using the 27-layer GGUF encoder supplies three constants in
`qwen38_vision_checkpoint()` and selects an attention schedule when it
composes the projector. The family command binds the named weights at their
original element types and extents, resizes the input planes, alternates the
F32 residuals through all 27 blocks, and writes the trained merger output.
The request supplies the image geometry. Each resize workgroup filters 32
adjacent columns across one or more 16-row bands. Larger batches assign more
bands or planes to each group. Within a plane, the group reuses its filter
tables and the same on-chip panel for both filter axes.

For small images, one workgroup normalizes each patch row. Larger images and
batches reuse those groups across rows, preserving the 256-thread reduction
order within each row. Learned positions restart at each image boundary.
[Projector command](vision_projector.loom), [encoder entries](vision_encoder.loom), [workgroup grids](vision_grid.loom)

| Checkpoint | Matrix and activation storage | Patch weight storage | F32 features per merged row | Head groups |
| --- | --- | --- | ---: | --- |
| Qwen3.8-27B | F16 | F16 | 5,120 | Serial |
| Qwen3.8-Flash-Next | BF16 | F32 | 2,560 | Parallel |

Each schedule processes four groups of four attention heads per image or
frame pair. Serial execution reuses one K/V bank after each group finishes.
Parallel execution gives the groups separate banks and launches them together.
Either schedule accepts F16 or BF16 matrices. Both retain the output order
and share weights across the independent images in a cohort. [Serial schedule](vision_attention_serial.loom), [parallel schedule](vision_attention_parallel.loom)

The encoder consumes two temporal patch weights for 16×16 spatial patches and
27 blocks with 16 heads of 72 channels and a 4,304-channel feed-forward
layer. The final projection maps four 1,152-channel patches to one feature
row. Its weight shape is `[feature_width, 4608]`, with one F32 bias per
output channel. Feature widths divisible by 128 fit the same tiled launch.
The F16 Qwen3.5-35B-A3B and BF16 Qwen3.6-35B-A3B projectors use 2,048
output channels. The same command runs the Ornith 1.5 122B and 9B GGUF
projectors at their trained widths of 3,072 and 4,096. A decoder that
consumes intermediate vision layers also needs its command to publish those
trained outputs.

Feature width determines one storage choice. For example, a 2,048-channel
output holds 2,048 floats per merged row, while its four patch residuals
occupy 4,608 floats. The command uses a second private residual buffer of
the size returned by the workspace query. At widths of 4,608 or greater,
the output allocation can host those residuals until the merger writes its
final features. [Workspace calculation](../../../motif/vision/qwen3_8/workspace.loom)

`vision_control.loom` tags compatible projections and consumes the native
packer's directory. A packed cohort uses the shared image provider to describe
contiguous F32 feature rows, submit the device work, and release the completed
batch. [Image provider](../image.loom)

A cohort groups pictures by their processed height, width, and plane count.
Their source sizes, pixel formats, and orientations can differ. For example,
three pictures resized to 288 × 416 each yield 468 patch rows and 117 decoder
rows. The linear and feed-forward layers can use one weight tile across the
boundary between two pictures. Attention stays inside each picture. Its
features begin at rows 0, 117, and 234 in request order. Pictures with
different processed shapes enter separate cohorts and keep their place in the
conversation.

Admission accounts for patch rows and prepared upload bytes. Forecasting
uses the same workspace query as the device command and includes retained
features plus one shared output root. Native serving keeps those roots alive
until their consumers finish.

The [tests](test/) use the real native chat caller, small tokenizers, and VM
checks for source-defined packet and streaming contracts. Learned service
checks in each model qualify the numerical stages and complete device lifetime.
