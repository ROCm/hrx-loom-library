# Author or adapt a model

A Loom model is a portable card plus the programs that implement its services.
The card connects those programs to exact compatible checkpoints, tokenizers,
and named presets. The library provides examples and reusable components;
publication does not require admission to the official catalog.

## Start from a fork

Fork this repository and clone your fork. From its root, select your installed
Loom SDK and build the small Moonshine package as a concrete starting point:

```sh
python dev.py setup --sdk
bazelisk build //model/moonshine-ai/moonshine-streaming-tiny:source //model/moonshine-ai/moonshine-streaming-tiny:archive
```

The [development setup](development.md#select-a-compiler) lists prerequisites
and shows how to select a local HRX checkout. That selection keeps compiler and
model edits in one build graph: there is no wheel reinstall or compiler-copy
step between edits and the next model build.

Bazel produces the selected card and its program files. It does not fetch model
weights or put them into the build cache. The [Moonshine development guide](../model/moonshine-ai/moonshine-streaming-tiny/README.md)
shows how to install each built representation and run its native service
checks. Use the corresponding guide for the model you are adapting.

## Put each fact in its owning file

Start from the package closest to your service and architecture, keeping its
reusable dependencies explicit. A model package has these responsibilities:

| File or directory | Responsibility |
| --- | --- |
| `model.json` | Model identity, program providers, supported asset variants, service versions, and presets. |
| `model.json.lock` | Exact asset identities; program files are versioned with the source checkout. |
| `OVERVIEW.md` | Standalone user instructions, upstream links, supported behavior, and licenses. |
| `README.md` | Developer entry point for composition, builds, and independent tests. |
| `BUILD.bazel` | Program libraries, model packages, and generated documentation. |
| `program/` | Model-specific preparation, orchestration, and device implementations. |
| `test/` | Small numerical/state cases and checks against independent model outputs. |
| `LICENSE.*` | License texts for the third-party material the package uses. |

A separate `serve.json` is useful for a deployment's aliases, placement, or
execution overrides. Users can also serve a fetched card directly; serving
configuration is not part of the model's identity.

For a new base model, use `model/<original-publisher>/<base-model>/`, matching
its original Hugging Face organization and name where available. Keep derived
quantizations under the original base model as variants. Changing a checkpoint
format is not enough to make it supported: the parameter loader and programs
must agree on its tensor names, shapes, and representation.

A card's parameter keys name scopes used by the programs. Multiple checkpoint
files can populate the same scope in order. Tokenizers and voice recordings
have explicit roles; they are not inferred from arbitrary filenames. Origins
name reusable acquisition locations, and each file can specify a different
remote name and local destination. Shared programs use card-relative origins,
such as `../../../program/text/qwen3_8/chat.loom`, so a checkout, fork, or
published snapshot supplies the entire implementation. Checkpoint origins
retain their independent upstream identities.

Program sets describe linker inputs and libraries. Source and bytecode
sets can implement the same service; bytecode still supports linking and
runtime specialization. JIT `config` values select program behavior, while
presets record canonical execution choices. Device placement and request-time
adapters remain deployment or request choices.

The [model-card reference](https://rocm.github.io/hrx-system/loom/serving/model-documents/#portable-model-cards)
and its [JSON schema](https://github.com/ROCm/hrx-system/blob/main/loom/py/loom/model/model-card.v1.schema.json)
own the complete format. Keep the card's schema and service versions explicit.
The [service-program guide](https://rocm.github.io/hrx-system/loom/serving/model-programs/)
defines the callbacks the programs implement.

A service's kind and version give each callback its export name. For a text
service at version 2, the host looks up `text_model_name_v2` directly. Dense
Qwen puts that name on the function that returns its identity and uses the
shared chat program for other roles. Its image component independently declares
version 1 and exports `text_image_prepare_v1`. The vision preset uses all three.
[Model identity](../model/Qwen/Qwen3.8-27B/program/identity.loom),
[chat policy](../program/text/qwen3_8/chat.loom), and
[image preparation](../program/text/qwen3_8/vision_prepare.loom).

## Reuse and check the implementation

Keep architecture-specific parameter interpretation and orchestration in the
model. Shared service policy belongs in `program/`, concrete launch contracts
in `kernel/`, and reusable representations and algorithms in `motif/`.
[Repository layers](development.md#repository-layers) explains these boundaries.
The [component-authoring guide](component-authoring.md) shows production and
test declarations, provider dependencies, and the local check commands.

Model programs use `loom_library` from `//build_tools/bazel:defs.bzl`.
A `loom_model` target selects a card preset and its compiler composition.
External weights, tokenizers, and recordings retain their acquisition
descriptors. Small fixtures and swatches can be declared build inputs.

A projection that consumes row-scaled F16 can share the format even when
its producer also performs normalization. The library exposes a complete
packing kernel, a workgroup operation for one row, and a pure function for a
producer that already has the row peak. [Packing activations](../kernel/ggml/quantize/README.md#row-scaled-f16)

A projection reading GGML weights can share the format at the point where
it consumes the data. A Q4_K or Q5_K kernel that already holds the four
header words can pass them to `ggml_q4_k_scaled_metadata` and reuse them
across eight groups. A kernel reading a complete group can request codes
and scales together. The model still chooses how many activation rows
reuse each weight load. [GGML weight readers](../motif/format/ggml/README.md)

### Compose paged attention

Take the cache layout from the kernel that writes it. For example, two layers
can both have 32 query heads and 16 logical positions per page. A sliding
layer might have 16 KV heads, 256 channels per head, and a 1,024-position
window. A global layer might have four KV heads, 512 channels, and a physical
stride of 32 positions between pages. The page table, stride, query scale,
and visible history are inputs to the same prefill traversal. The layer
binds its K and V views and chooses where to publish the output.
[Paged prefill and executable caller](../motif/tensor/test/attention_prefill_paged_test.loom)

For a packed F32 query and a dense F16 cache arranged as
`[layer, K/V, slot, KV head, channel]`, the planar prefill entry selects
both planes and packs the query across cooperating waves. The model passes
the resident's page IDs as a view. Two models can locate that view at
different byte offsets and use the same prefill implementation.
[Planar cache example](../motif/tensor/test/attention_prefill_planar_test.loom)

For single-query decode on a 32-lane subgroup, the layer maps a logical
position to its physical K and V rows and passes those views to
`attention.decode_tile_f16`. Its register tile can cover all 16 rows or a
smaller power of two. The visibility interval is in logical positions either
way. The tile returns the softmax peak, mass, and weighted channel sums.
One workgroup can carry those values across pages or several can produce
partial results for a merge. The same library tests check both against a
double-precision reference. [Decode caller](../motif/tensor/test/attention_decode_page_test.loom)
and [attention schedules and layouts](../motif/tensor/README.md).

When query heads share a KV head, pass their scaled channels to
`attention.decode_queries_f16` as a `vector<[%queries]x[%width]xf32>`.
For example, with four query heads per KV head and 256 channels per head,
two 32-lane subgroups can take two queries each. Each lane supplies eight
channels per query. Its subgroup reads the same eight KV rows once for both
queries, carrying a separate peak, mass, and weighted sum for each. Two
such visits cover a 16-position page. A caller that distributes queries
differently can reuse the same loaded rows through `attention.load_decode_f16`
and `attention.decode_rows_f32`. [Grouped-query example](../motif/tensor/test/attention_decode_queries_test.loom)

For consecutive tokens sharing a KV head, pass one begin and end per token
to `attention.decode_query_ranges_f16`. Four verification tokens can read
the same physical panel while each sees only its own causal prefix. A
partition with no visible keys contributes zero mass. [Independent query
intervals](../motif/tensor/attention_decode_query_ranges.loom)

When splitting long histories across workgroups, the layer's window and
the context capacity give the launch an upper bound. A sliding layer with
a 512-key window and 32 keys per split needs at most 16 splits per KV head
and token. A full-history layer in the same command uses the context
capacity. At execution, each token's visible history determines how many
partials the split kernel writes and the merge reads. Timing both kernels
together captures the extra reads when smaller splits produce more partials.

The returned state also lets layers share the reader when their outputs differ.
Ordinary attention divides the merged channel sums by the merged mass. A gated
layer can multiply that result by its per-channel gate. A learned attention
sink contributes a score but zero values. Inkling seeds one partition per
query with `(peak = sink, mass = 1, sums = 0)` and starts every other partition
empty. Merging then counts the sink exactly once, even when no cache row is
visible. [Inkling decode](../model/thinkingmachines/Inkling-2-Mini/program/attention_decode.cxx)

### Find the kernel a request runs

Each preset's preparation program can name device entries at runtime.
`prepare.stage` takes the name of a command, and `prepare.dispatch` takes the
name of a kernel. For example, dense Qwen reads the bytes for
`qwen38_dflash_propose` from a global when it prepares its speculative
decoder. That command has a caller even though the host source contains no
`command.launch @qwen38_dflash_propose`. When shrinking a package, include
the roots from its image and draft presets as well as ordinary text decode.
[Qwen preparation](../model/Qwen/Qwen3.8-27B/program/prepare.loom),
[proposal command](../model/Qwen/Qwen3.8-27B/program/dflash_proposal.loom).

Start at the card's serving command and follow the conditions on each launch.
For example, a warmup accepts positive token counts and selects a matrix
kernel at five or more. Only one to four tokens reach its other branch. If an
eight-row kernel in that branch requires more than four tokens, it can pass
every direct kernel test and still serve zero requests.

When the token count is a JIT configuration value, link the actual command
root for the deployment target with counts on both sides of the crossover.
The `loom-check` directive `emit command-program @name report-json` shows the
selected entry points, bindings, and workgroup counts. A request-time decision
can leave both kernels in that plan. Their launch configurations can give the
inactive kernel zero workgroups.

Inkling reads the live and scored row counts from the same
request packet. With 32 live rows, scoring 31 chooses sparse expert
projections and scoring all 32 chooses matrix projections. With 64 live rows,
even one scored row selects matrix projections. One command handles all three
requests. [Serving command](../model/thinkingmachines/Inkling-2-Mini/program/target_advance.loom),
[schedule predicate](../model/thinkingmachines/Inkling-2-Mini/program/expert_panel.loom).

The device test changes just the scored count from 31 to 32. Both runs must
produce the same expert assignments. The sparse run must also build a panel
directory, while the matrix run must leave the directory's sentinel intact.
[Expert panel test](../model/thinkingmachines/Inkling-2-Mini/test/expert_panels_test.loom).

When a device classifies work for a stack of decoder layers, read the live
rows, padded rows, and worklist lengths together, immediately after the
classifier. Pass those SSA values through the layer commands. Loom can then
compute the indirect grids once and reuse them across layers, including
concurrent projections. Reading each count inside each launch gives it a
new observation point. A later producer that changes the worklist starts a
new set of observations. [Device-counted projections](../program/linear/README.md)

### Add a speculative decoder

A drafter proposes tokens. The target model evaluates the anchor and those
proposals together, drawing its next token at each position with the request's
sampler. Once those IDs are available, the same feedback operation works for
a dense model, a mixture of experts, or a different trained draft head.

For contiguous IDs, the first input row holds the anchor. The C++ helper is
available from `"motif/sequence/verification.h"` through the
`//motif/sequence:verification_cxx` dependency.

```cpp
unsigned count = sequence::publish_verified_prefix(inputs, target_draws, output, limit, eos);
```

Here `limit` bounds all three spans, including the request's remaining output
credit. The returned count is both the number of IDs written and the number of
target input rows whose state can be committed. The last published ID supplies
the next input if generation continues. A Loom caller can pass independent
extents and interleaved input records directly to the
[verification motif](../motif/sequence/README.md).

For example, a drafter offers `A B C`. The target processes `anchor A B C` in
one batch and draws `A X Y Z` after those inputs. The verifier publishes
`A X` and returns two. The model commits the rows for `anchor A` and uses
`X` as the next input. If the target draws `A B C Z` instead, it can publish
all four IDs, including the bonus token `Z`. EOS or the request's remaining
output credit can shorten either result.

The model owns the trained proposal and the state associated with those rows.
Inkling returns the count to its history commit. Qwen also builds a compact
list of spans for recurrent replay. Both Qwen's MTP head and its separate
DFlash2 checkpoint use the same feedback kernel.
[Inkling C++ caller](../model/thinkingmachines/Inkling-2-Mini/program/draft_feedback.cxx)
and [Qwen Loom caller](../kernel/sequence/qwen3_8/accept.loom).

Request sampling can also come from the library. Both families use
`//program/text:sampling` to resolve defaults, overrides, and the request seed.
Each model binds the resulting options to its own resident session. Inkling
resets its estimate of useful draft length when it reuses a resident.
`//program/text:resident_storage` writes the four private arena ranges that
the service materializes for each resident. Models with the five-word history
layout also use this provider to update the fork position and the two
recurrent-state origins. [Text service providers](../program/text/README.md)

The drafter also decides how many tokens to offer. Flash-Next's MTP head
offers the token it just computed, then uses confidence to decide whether
another neural step is worth running. Inkling's DSpark head can leave its
last guess out of the packet when verifying that guess would cost more than
it is expected to save. The verifier consumes the prefix each head actually
offers. Both choices can vary by request within the same batch.
[Flash-Next proposal](../kernel/sequence/qwen3_8/mtp_proposal.loom)
and [Inkling proposal scoring](../model/thinkingmachines/Inkling-2-Mini/program/draft_scoring.cxx).

Two heads trained against the same target can also share the activations
that feed them. A model author adding Radix DSpark to Qwen3.8-27B can reuse
DFlash2's capture of transformer layers 5, 19, 33, 47, and 61, counting from zero.
A reference that includes the embedding as hidden state zero calls these
states 6, 20, 34, 48, and 62. For each token, the Qwen target writes the five
5,120-element rows side by side. Each head reads that row of 25,600 features,
applies its own projection to 5,120 values, and normalizes the result. The
weight format selects the contraction. The target can produce the features
once regardless of which compatible head consumes them.
[DSpark checkpoint configuration](https://huggingface.co/RadixArk/Qwen3.8-27B-DSpark/blob/b9a5dbdf03bc999c6c73c426b19c2d9041cea393/config.json),
[Qwen's DFlash2 command](../model/Qwen/Qwen3.8-27B/program/dflash_context.loom),
[library weight projections](../motif/linear/ggml/README.md), and
[row normalization](../motif/tensor/rmsnorm.loom).

To verify seven guesses, the target processes the anchor followed by all seven
proposals. The draft forward pass has its own row layout.
Inkling and Qwen DFlash2 process the anchor and seven masks, then score rows
1 through 7. Radix DSpark on Qwen processes the anchor and six masks. Row 0
already predicts the first guess, and row 6 predicts the seventh. Every row in
this block can attend to every other row. Adding a visible mask changes even
the earlier predictions, so the trained block length matters before attention
as well as when selecting the scores.
[Inkling's feature selection](../model/thinkingmachines/Inkling-2-Mini/program/draft_block.cxx),
[Qwen's DFlash2 row selection](../model/Qwen/Qwen3.8-27B/program/kernel/dflash_proposal.loom),
and [Radix's reference generation loop](https://huggingface.co/RadixArk/Qwen3.8-27B-DSpark/blob/b9a5dbdf03bc999c6c73c426b19c2d9041cea393/dflash.py#L434).

Both Qwen heads use 32 query heads, eight K/V heads, and 128 channels per
head. DFlash2 uses a 2,048-position sliding window and ordinary rotary
positions. Radix uses full attention in all five draft layers and YaRN
rotary scaling. A shared attention kernel needs the head's visible history
range and correctly rotated queries and keys. A short prompt can exercise
all the arithmetic and still miss a window that drops the first committed
token on a longer request.
[DFlash2 checkpoint](https://huggingface.co/z-lab/Qwen3.8-27B-DFlash2/blob/50307d4c4cde6860d4eee73e2547cd786fe8e8a4/config.json) and
[Radix checkpoint](https://huggingface.co/RadixArk/Qwen3.8-27B-DSpark/blob/b9a5dbdf03bc999c6c73c426b19c2d9041cea393/config.json).

Even within DSpark, the checkpoint determines how one guess influences the
next. Inkling updates a 256-element recurrent state after each proposed token.
Radix's Qwen head looks up a 256-element row for the preceding token and
projects it into a bias over the vocabulary. Each head can use the library's
weight projections and return a per-request prefix of token IDs to the same
verifier. Their trained updates and the activations they read belong in the
proposal program.
[Inkling's recurrent step](../model/thinkingmachines/Inkling-2-Mini/program/draft_recurrence.cxx)
and [Radix's Qwen head](https://huggingface.co/RadixArk/Qwen3.8-27B-DSpark/blob/b9a5dbdf03bc999c6c73c426b19c2d9041cea393/dspark.py).

For a greedy head with a learned correction, even a word far down the base
ranking can win. Fully scoring a few nominees establishes a lower bound.
For example, once a word scores 12, another with a base score of 5 and a
maximum correction of 3 can skip the weight read. A word with a base score
of 7 and a possible correction of 8 still needs evaluation. For a dot
product, the product of the two vector norms bounds the correction. The
bound must cover floating-point roundoff. Keeping candidates at the threshold
preserves the head's token-ID tiebreak. Inkling uses the runner-up's score
as its threshold because its confidence depends on the margin. A greedy
head with a separate confidence projection only needs the winner. Sampling
also depends on the probability mass of the other words.
[Inkling's vocabulary scoring](../model/thinkingmachines/Inkling-2-Mini/program/draft_scoring.cxx).

When bringing up a head, freeze the features for a short token prefix and
feed those exact rows to the reference drafter and the new implementation.
Use the same target-selected anchor in both runs. Check the proposed IDs
in order, including the first prediction after that anchor. Then exercise a
rejection and continue from the serving target's correction.
Matching a whole reply can hide a drafter that gets every guess wrong because
the target still supplies the right tokens. Measure the number of guesses
offered, the number accepted, and completed tokens per second at both single
and concurrent requests. Extra verification rows compete with other live
requests for the same device.

### Attach a pixel projector

A picture contributes a run of feature rows at its position in the prompt. The chat formatter knows where the picture occurs. The projector knows how many channels it produces. The formatter computes the number of rows from the trained image geometry and puts it in the image descriptor. The encoder consumes that count. For example, a 223 × 117 Inkling image covers a 6 × 3 grid after merging, so its marker covers 18 decoder positions of 2,304 channels each. The learned image header occupies its own vocabulary position. [Inkling content formatter](../model/thinkingmachines/Inkling-2-Mini/program/vision_content.cxx)

For a projector that writes consecutive F32 rows, the model's finite batch callback can describe the result in one call. Here `%one` counts the picture in the batch, `%rows` comes from its prepared header, and `%channels` is the decoder feature width.

```loom
%plan = func.call @text.image.dense_rows(%one, %rows, %channels) : (index, index, index) -> (buffer)
```

The shared text provider submits the stage, collects its output, and gives the service the offsets it needs to gather the rows into the decoder's input. The model binds its weights, chooses its encoder command, and describes which bytes are the image placeholders. Qwen and Inkling use the same tiled matrix primitives, while each supplies the patch layout and alpha background its checkpoint expects. [Finite image provider](../program/text/image.loom), [Qwen model composition](../model/Qwen/Qwen3.8-Flash-Next/BUILD.bazel), [Inkling projector](../model/thinkingmachines/Inkling-2-Mini/program/vision_projector.loom)

For the Qwen3.8 GGUF encoder, the family command supplies the layer order, scratch lifetimes, and typed weight bindings. The model's checkpoint function gives the matrix precision, patch weight precision, and language feature width. Flash-Next uses BF16, F32, and 2,560 respectively. Both service preparation and device projection read that feature width. The build selects the attention schedule and supplies the model's weight placement policy. The request supplies the image dimensions and number of planes. [Encoder contract](../program/text/qwen3_8/README.md), [Flash-Next checkpoint](../model/Qwen/Qwen3.8-Flash-Next/program/vision_checkpoint.loom)

```python
loom_library(
    name = "vision_checkpoint",
    srcs = ["vision_checkpoint.loom"],
)

qwen38_vision(
    name = "vision",
    attention = "//program/text/qwen3_8:vision_attention_parallel.loom",
    checkpoint = ":vision_checkpoint",
)
```

A decoder with a compatible image checkpoint can use this projector independently of its text architecture. For example, an F16 matrix checkpoint with F16 patch weights and 2,048 language features returns `false, false, 2048` from `qwen38_vision_checkpoint`. The projector supplies its matrix target bindings and a default 256 × 256 still-image stage. The image service supplies the actual height, width, group count, and plane count for each request.

The Inkling end-to-end check puts two distinguishable pictures of different sizes in one message, saves a checkpoint before the assistant names either picture, and forks two questions about the same history. Changing only the referenced picture should change the answer. The projector should run twice for the initial message, zero times for either question about a retained picture, and once for a single new upload. A separate device check that shortens a preceding speculative request exercises the row movement that single-request chat tests miss. [Inkling image checks](../model/thinkingmachines/Inkling-2-Mini/test/README.md#image-conditioned-conversations)

### Derive compiler files from provider dependencies

The [Qwen composition](../model/Qwen/Qwen3.8-27B/BUILD.bazel) declares primary
`inputs` and independently selected `libraries` as Loom provider targets.
For its text service, those roots are:

```python
inputs = [
    "//model/Qwen/Qwen3.8-27B/program:prepare",
    "//program/text:sampling",
    "//program/text/qwen3_8:chat",
    "//model/Qwen/Qwen3.8-27B/program:identity",
],
libraries = [
    "//model/Qwen/Qwen3.8-27B/program:commands",
    "//program/text:resident_storage",
    "//program/text/qwen3_8:encode",
    "//program/text/qwen3_8:epoch",
    "//program/text/qwen3_8:epoch_dispatch",
    "//program/text/qwen3_8:publish",
],
```

Each provider owns its direct `deps`, original `srcs`, importer settings, and
auxiliary `data`. Analysis carries their transitive closure into the package
and the card. A shared template's new motif dependency therefore reaches every
managed consumer without another flattened list in a model BUILD file.
Runtime-selected stages still need declared dependencies: analysis cannot infer
provider names constructed by a running preparation program. Production
providers exclude check programs and independent test oracles; those belong
to separate `loom_test` inputs.

`form` selects `sources` or `module` for the complete provider closure.
Sources are the original declared files, which may themselves be bytecode;
module selects each provider's merged relocatable output. The program-set key
has no format semantics. Qwen offers source and archive packages. An archive
contains per-provider bytecode modules that are linked and specialized at
runtime. Its `prepare` provider retains the auxiliary weight policies in both
forms.

Refresh the checked-in compiler lists after changing the graph:

```sh
python dev.py model-card --check
python dev.py model-card --fix
```

`--check` prints a unified diff and fails when the card differs. `--fix` writes
that diff; running it again leaves the file untouched.
`--target=//model/Qwen/Qwen3.8-27B:all` restricts the query and can be repeated.
Both modes use
Bazel analysis, without running the compiler, downloading weights, or building
the listed bytecode. The normal authoring test command and commit hook check
managed cards. Hook checks require complete staged build/card changes and a
matching file inventory, so they cannot validate an unstaged glob addition.

Synchronization writes `inputs`, `libraries`, and their compiler annotations.
Authors control explicit origins, per-file acquisition locations, model facts,
services, variants, presets, execution configuration, and asset locks. Several
preset targets may name one program set only when they describe the same
compiler closure. Explicit `files`/`data` mappings remain available for
compositions whose cards are maintained by hand.

Generated paths are relative to the repository root. For a nested card,
synchronization supplies the relative path back to that root when a managed
program set has no explicit origin. For example, the Qwen embedding card at
`model/Qwen/Qwen3-Embedding-0.6B/model.json` gets `"origin": "../../../"`
and acquires providers from the same published snapshot.
Fetch places `model.json` at the installation root and preserves the selected
repository-relative tree beneath it. The authored
`directory` follows that layout, such as `model/Qwen/Qwen3.8-27B/program`.
Runtime paths remain relative to the installed card; serving does not discover
a Git root. A bytecode publication must provide its generated modules at the
declared origin; synchronization does not publish them.

Provider-derived composition currently requires providers in the same Bazel
repository and literal importer options. A source importer using
`$(location ...)` options cannot yet be projected to a portable card and fails
analysis. The explicit mapping form can still describe such a composition.

### Preserve special tokens in chat output

Check the publisher's tokenizer before choosing how to split reasoning,
answers, and tool calls. Qwen3.8's `<think>` and `</think>` are ordinary text,
so its [chat program](../program/text/qwen3_8/chat.loom) uses the shorter
callbacks. Those callbacks skip special tokens.

When a boundary is a special token, keep the original tokenizer and extend
both callbacks together. A v2 text service exports this pair.

```text
text_output_next_v2(response: buffer, cursor: i64, state: i64, phase: i32, controls: buffer) -> (i64, i64, i64, i64)
text_parse_tools_v2(schemas: buffer, suffix: buffer, controls: buffer, truncated: i64, suffix_origin: i64) -> buffer
```

Each row in the borrowed `controls` buffer gives the start byte, exclusive
end byte, and token ID as three little-endian `i64` values. Both offsets
are absolute in `response`. When Inkling generates `why` followed by its
`<|end_message|>` token, the row is `(3, 18, 200010)`. Publish the bytes
before byte 3 on the current channel, then consume through byte 18 and
close the message. Ordinary tokens spelling the same text produce no row.
Test both cases with generated token IDs, since decoding to text first
loses the distinction.

The service consumes the terminal token itself and drops rows as the
cursor advances. Leave the cursor at the start of a tool call so the tool
parser receives the whole frame. Subtract `suffix_origin` from each byte
offset to index `suffix`. Rebuild any packaged bytecode after changing the
exports.

### Exercise the model

Run the small program and numerical tests during iteration:

```sh
bazelisk test --config=asan --config=amdgpu //model/moonshine-ai/moonshine-streaming-tiny/program/... //model/moonshine-ai/moonshine-streaming-tiny/test/...
```

Full-model checks use a separately provisioned installation and the **current
built programs**, with independent inputs and expected outputs. Follow the
model's developer README to select those checks and provide its assets. The
card, lock, programs, and test inputs determine cache identity; full checkpoint
bytes stay outside Bazel. Tests trust the provisioned assets to match the lock,
while `loom-fetch` owns acquisition verification.

Checked-in locks use version 2 with `"scope": "assets"`. Editing a program or
adding a provider needs no checksum update or `--no-lock`: Git versions the
source, and Bazel tracks its declared inputs. Shared providers follow the same
checkout or publication as the model card, without per-model library pins or
origin overrides.
The repository authoring check rejects complete locks alongside model cards.

Fetch copies programs and auxiliary files by default while sharing asset
storage. An edit therefore affects only that installation, and repeating fetch
preserves it. `--materialize=share` explicitly shares every file;
`--materialize=copy` also copies weights and other assets.

Named origin overrides can reuse local assets. `--no-lock` permits experiments
with different asset bytes, while `--offline` requires local or cached inputs. The
[fetch guide](https://rocm.github.io/hrx-system/loom/serving/workflows/fetch-and-serve/#reuse-local-assets-and-configure-a-deployment)
explains these controls. The [live-development guide](https://rocm.github.io/hrx-system/loom/serving/workflows/live-model-development/)
covers compatible program replacement on a running server.

## Document and publish

Write `OVERVIEW.md` so it works without the surrounding repository: introduce
the model, link its upstream sources, state supported inputs and hardware,
and show acquisition followed by a real request. Use absolute publication
links in this overview. The generated reference appends variant and preset
settings, exact asset URLs, scopes, and destination paths from the card:

```sh
bazelisk build //model/moonshine-ai/moonshine-streaming-tiny:reference
```

The output is
`bazel-bin/model/moonshine-ai/moonshine-streaming-tiny/reference.md`. The action
reads the card, overview, and optional lock, without downloading weights.
Outside Bazel, the SDK provides the same generator:

```sh
python -m loom.model.documentation --card model.json --overview OVERVIEW.md --card-url https://example.org/my-model/model.json --output reference.md
```

After changing assets, refresh the authored lock with
`loom-fetch model.json --update-lock --all-variants` to cover every compatible
choice, or select one variant for an exact subset. This all-variants update
reads only assets; it does not require source files or generated bytecode to be
present. Lock updates and asset acquisition run outside Bazel. Keep development
output and locks outside `bazel-bin`, as the
[Moonshine package guide](../model/moonshine-ai/moonshine-streaming-tiny/README.md#install-built-providers)
demonstrates.

An immutable publication can additionally seal every program and auxiliary
file with `--update-lock --lock-scope=all`. Generate that complete lock beside
the published artifacts rather than checking it into the source tree. Its
program commitments apply to those output bytes and must be regenerated when
the representation changes. The [acquisition reference](https://github.com/ROCm/hrx-system/tree/main/loom/py/loom/model#acquisition)
defines both scopes and their version compatibility.

Publish the card, its adjacent lock, and referenced program files at locations
reachable through their declared paths and origins. Retain the source and
checkpoint licenses. A GitHub repository, a Hugging Face repository, or another
HTTPS host can supply those files; users pass the raw `model.json` URL to
`loom-fetch`, then the installed card to `loom-serve`.

An independent model repository can use the SDK format and
[public HRX build rules](https://rocm.github.io/hrx-system/loom/workflows/build-with-bazel/#depend-on-hrx)
without this repository's layout or policy wrappers. Reusable library providers
can be dependencies instead of copied implementations. Neither a fork nor an
independent model needs an entry in the official `catalog.json`.

For a proposed official addition, follow the [contribution scope](../CONTRIBUTING.md#scope)
before doing a large port. The official catalog is generated from its selected model cards
with `python -m loom.model.catalog`; `//build_tools/bazel:catalog_test` checks it
against those cards without reading weights. Its checked-in BUILD declaration
is the authoritative list, not a second inventory in this guide.
