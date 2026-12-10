# Inkling device programs

The target input and each DSpark anchor use the same embedding command.
The GGUF presets bind Q8_0 vocabulary rows and F32 normalization gains.
The command also accepts the publisher's BF16 vocabulary and gains directly.
It specializes both reads when binding the checkpoint, normalizes in F32,
and writes one 2,304-element BF16 row per token. A learned mask and an
encoded image already supply hidden vectors. [Token embedding](embedding.loom)

Attention and residual commands refer to one set of coefficient names, such as
`blk.5.attn_k_conv.weight`. The GGUF checkpoint supplies the F32 table
directly. The `prepare_publisher` provider resolves that name to
`model.llm.layers.5.attn.k_sconv.static_w` and widens its BF16 values at
activation. On full-attention layers this also transposes the table and
reverses its four time taps. Both paths bind the same 1,024-by-4 F32 view.
The draft checkpoint keeps its own direct weight policy. The public GGUF
presets use the smaller preparation dependency graph.
[Publisher bindings](publisher_weights.cxx) · [Weight preparation](../../../../program/weights/)

Every text registration embeds the incoming tokens, runs the same 48 target
visits, and returns a next-token decision for each scored row. With DSpark,
`advance` captures four target activations and `propose` reads them to
produce guesses. With draft depth zero, preparation registers only
`advance_only`. It binds the target checkpoint, reuses the rolling residual
for the intermediate visits, and writes one selected token per span into the
deployment workspace. [Command entry points](advance.loom) · [Target advance](target_advance.loom)

The command samples the live row count from the device packet once and
passes that value to the kernel launch configurations. Loom computes their
indirect workgroup counts together. Replaying the command with a new packet
changes the work without compiling another kernel. Zero live rows skip the
embedding. A single row skips expert panel construction. Each embedding
workgroup retains a whole row through normalization and stores its result.

Each 16-token page starts with 64 target K/V head planes, eight for each
full-attention visit. By default each head stores 2,048 BF16 keys and
2,048 BF16 values. Setting `inkling.attention.history.compact` to `true`
stores 2,048 signed key bytes, 2,048 E4M3FN value bytes, and sixteen FP16
key scales per head. Target-only pages take 524,288 bytes in BF16 and
264,192 bytes in compact mode. With DSpark, sixteen BF16 draft rows follow
the target planes, adding 64 KiB to either page. The [page geometry](history.loom) supplies the stride to the
VM allocator and the matching storage format to every attention kernel at
specialization time. Each writable endpoint carries the 1,024-position
sliding windows and three prior convolution rows. Speculation also reserves
the tentative successors, draft windows, and recurrent anchors. Saving a conversation shares its pages.
Forking gives the child a writable endpoint so rejected guesses leave the
parent intact.

`@inkling_state_commit` publishes one target visit after its attention and
expert outputs are available. At a full-attention visit it follows the
session's page map and places keys and transposed values in the layout read
by the attention matrix. At a sliding visit it keeps the final occupant of
each ring slot, even when a prompt spans several turns of the ring. The
first accepted row of a fork brings the still-visible window and the two
preceding convolution taps into the child's endpoint.

The decoder visits six prelude layers, the same twelve core layers three
times, and six coda layers. Its command carries the active row buffer
through all 48 visits. Each core pass restarts at the saved prelude and
can read the preceding pass's midpoint and endpoint. With DSpark the fifth, 23rd,
and 41st visits write directly into the draft model's buffers. The last
normalization produces its fourth feature. Loom specializes this loop
when it records the command. [Decoder loop](target_layers.loom)

The target command takes a zero-based visit number. Visits 6, 18, and 30
all read `blk.6` from the checkpoint, but each reads and updates its own
history. Every sixth visit uses full attention and binds that layer's
learned key and value tap projections. The other visits use sliding
attention. The caller can pass a single hidden row for query, key, and
value, or three independently controlled rows during recurrence. The
packed projection and staged K/V remain live through history commit.
The gated rows feed the output projection and its optional adapter.

The attention input projection reads the five original Q8_0 matrices in one
launch. It writes 8,576 BF16 values per live token in query, key, value,
gate, and relative-position order. Full attention and recurrent messages can
supply separate query, key, and value inputs. Gate and relative position use
the query input. The subgroup path decodes one weight row across up to
`inkling.attention.panel` live tokens. Starting at four rows, native wave32
matrix hardware uses the same 16×16 tile as the vocabulary and attention
output projections. Each workgroup takes one tile of output channels and
live token rows, reads its weights from one of the five matrices, and
retires after publishing the result. Its four waves synchronize once to
combine their K32 partials.

For long prompts the input projection and the 3,072-to-2,304 attention
output projection share a 128-token by 128-channel matrix tile. Eight waves
reuse the staged activations and Q8 codes. Each 32-code dot product takes
its original checkpoint scale before it joins the FP32 sum. The same tile
handles a partial final group of tokens.

Each attention visit also projects its query into 24 learned attention sinks.
Full-attention visits project the key and value into 32 convolution taps each.
The projection command selects the checkpoint's tensor names at registration.
Both files supply the same row-major BF16 matrices directly to the kernel.
Below 64 live tokens, a workgroup shares each weight read across up to four
tokens. Larger packets use 16×16 matrix tiles for the same projection.

Preparation combines the current projected keys and values with three earlier
positions in each request. A resumed span takes those positions from its
checkpoint until they are available in the current packet. It clips each key
and query to the model’s norm bound, normalizes values, and adjusts full
attention's query and relative-position channels beyond 8,192 tokens. One
workgroup handles the 128 channels of a head. Larger packets reuse that grid
without adding work for inactive requests.

In compact mode, full-attention queries and keys round to signed bytes with
a power-of-two scale per token and head. Normalized values round to E4M3FN after scaling
by 32. This rounding can change next-token probabilities even with the same
checkpoint weights. Prompt attention expands stored keys to BF16 and values
to FP16 for its matrix products. The verifier can read the same query as signed bytes. For `n` live rows, the
K/V buffer holds
`n × 2,048` BF16 elements followed by `n × 8` BF16 key scales. The query
buffer holds `n × 24 × 144` BF16 elements, then `n × 24 × 128` signed bytes
and `n × 24` BF16 scales. Sliding visits use the dense BF16 fields.

During prefill, six waves share one K/V tile across 32 positions and the
three query heads that read that K/V head. Each request span keeps its own
causal bounds. Full-attention visits merge an earlier prefix and apply the
learned position bias within its 1,024-position window. Queries occupy matrix
columns in both passes. Each pair of lanes shares one query maximum, and
the value product accumulates in FP32. BF16 mode splits a probability into
its leading BF16 term and its rounding remainder. Compact mode uses one FP16
product and scales distant probabilities by eight and values by one eighth to
keep small weights representable. Softmax peaks and mass stay in FP32.
The recent-window pass rotates learned distance scores into key order in the
space it later uses for output. After normalization it gates all 128 channels
per head.

For long full-attention visits, an earlier dispatch handles complete pages
outside the position-bias window. Twelve waves share two pages across 64
queries and three heads. Keys and values each have two contiguous halves
in workgroup memory. The dispatch publishes a maximum, 16 denominator
stripes, and 128 weighted channels per head for the prompt kernel to merge.

When several sessions continue a common checkpoint, the command allocates
`inkling_history_plan_bytes()` once and launches `inkling_history_sharing`
before the attention visits. The planner counts consecutive *physical* pages
shared by every span. Prompt attention can load those pages once for several
sessions. During speculative verification, each span keeps at least one private
partition for its suffix.

When DSpark proposes several tokens, the full-attention verifier computes a
partial result per query head and history shard. For a shard entirely before
the learned bias window, each wave puts up to sixteen (token, head) pairs
in its matrix columns. It reads a committed key or value fragment directly
from the page and shares that read across the columns. BF16 uses the stored
keys and queries directly. Compact history takes a signed-byte dot product,
then applies the token and query scales. Both paths retain a second probability
term in the value product. For a shard containing recent or tentative tokens,
three waves stage the page together, apply the learned bias, and mask future
tokens. The scalar and matrix verifiers publish the same peak, mass, and
128 weighted channels for the final reduction.

A rank-two LoRA on the attention output takes the same 3,072 gated features
as the base projection. Its FP32 factors have shapes `[2, 3072]` and
`[2304, 2]`. One workgroup computes both rank coordinates once per token
and adds the scaled correction to all 2,304 BF16 output channels. The
caller supplies the effective strength, including the adapter's alpha/rank
factor. A command for a base model can omit this launch entirely.

The rank-one GGUF adapter also changes the token embedding and each expert
down projection. For token `t`, the embedding adds
`strength * A[t] * B[channel]` to the decoded Q8 row before computing its
RMS. Target tokens and DSpark anchors use that same embedding. The attention
output uses one factor pair per layer. Each of the eight selected experts
uses its own pair to update its BF16 output before the router mixes them.
All factors are F32. The base and adapted embedding kernels specialize one
template. A base registration supplies only the original embedding parameters.

The router projects each 2,304-channel BF16 activation onto 128 experts.
It reads BF16 weight rows directly from the publisher checkpoint and FP32
rows from the GGUF. Short packets reuse each weight read across four tokens.
From 64 live tokens, a wave32 matrix target computes scores for 32 tokens
and 16 experts per wave. Each K16 partial joins an FP32 sum. For FP32
weights, tiles with low coefficient bits also contract the residual terms.
Other targets distribute the same expert columns across their subgroups.
[Checkpoint bindings and selection](expert_route.loom)

The decoder queries its queue's compute unit count once and passes it to
every attention and expert visit. It calls `@inkling_target_experts` with
the visit ordinal, live row count, matrix choice, and adapter setting.
Attention and experts use the same ordinal to select checkpoint weights.
The command routes each input once and builds one assignment directory for both projections. The model package supplies `@inkling_project_experts`, which binds the selected layer's tensors and writes the gated activations and down projections to the caller's workspaces. The common command can then apply a down-projection adapter at the original token and choice slots before combining the eight outputs. [Routing and adapter placement](target_experts.loom)

| Checkpoint | Layers 0–19 | Layers 20–23 | Router gain |
| --- | --- | --- | --- |
| GGUF | Packed NVFP4 weights, BF16 activations | Q8_0 weights, BF16 activations | Weight each down result in the final sum. |
| Publisher | NVFP4 weights and activations | MXFP8 weights and activations | Weight the gated activation before rounding it for the down projection. |

Each command package links one projection implementation. The GGUF base and adapter share the same decoder. The publisher decoder binds the original weight, scale, and normalization tensors as typed views into the checkpoint. All three use the same routing, live sparse or matrix selection, and output row order. [GGUF bindings](gguf_expert_projection.loom) · [Publisher bindings](publisher_expert_projection.loom)

The router ranks each token's 128 sigmoid scores with a learned per-expert
bias and selects eight experts, breaking ties by lower expert ID. It scales
the eight original sigmoid scores to sum to eight. Gate and down projections
share one sorted list of token/choice assignments per expert.
Sparse projections group these assignments into panels of up to eight tokens
and reuse a quantized weight packet across the occupied rows.
The [shared expert panel layout](../../../../motif/linear/README.md#routed-expert-panels) starts after the per-expert row lists. `@inkling_expert_panel_count` reports how many panels to visit.
`@inkling_load_expert_panel` gives the expert, the number of occupied entries
(one through eight), and their packed row/choice indices. A contraction can
use the occupied count to specialize its dot-product loop. For a single token
the reader gets the eight experts directly from the router output.

The advance command selects matrix projections at 32 live rows when every row
requires a target score, as in speculative verification. For mixed packets
and prompt chunks it selects them at 64 rows. Matrix projections read the
sorted lists directly, so the panel directory dispatch has zero workgroups.
In a matrix projection, two neighboring 16-row fragments reuse one staged
panel spanning 64 reduction channels. Its logical strides describe the
transposed weights. Each subgroup loads both operands as matrix fragments.
The NVFP4 loop contracts each activation fragment with two weight panels.
Gate/up gathers one input row per token and combines the two products with
the capped SwiGLU. Down reads each intermediate at its original token/choice
slot and writes the two products to adjacent 64-column panels. Both look up
the destination row once per pair in the router's sorted list. The quantization
codebook turns each 16-weight packet into a BF16 vector. Q8_0 stores the
scale alongside each block of 32 signed weights. Its matrix path stages the
integer codes exactly in BF16 and applies the FP32 scale after both K16
products. Gate and up share an activation tile, while down produces one
64-column output tile. Both formats use the same fragment-to-routed-row
mapping to publish their results. NVFP4 also binds one
FP32 scale per expert for gate/up and another for down. The sparse and
matrix projections use the same weights and accumulate into F32.

The publisher matrix kernels consume NVFP4 in layers 0–19 and MXFP8 in layers 20–23. A gate row immediately precedes its matching up row in both formats. The packet reader stages the scaled BF16 operands, then the same paired contraction used for GGUF reuses each left fragment across both right tiles. The publisher applies the router gain to the clipped activation before rounding to BF16 and preparing the down input. Moving that gain past the down projection changes the quantized activations. [Publisher matrix kernels](publisher_expert_matrix.cxx) · [Block-scaled packets](../../../../motif/format/block_scaled/)

The publisher prepares one hidden row per token and eight intermediate rows, one per routed choice. An NVFP4 row stores its original peak followed by two packed words and a scale word for each sixteen channels. Each workgroup handles a whole row, then strides to the next row assigned to it. MXFP8 keeps BF16 storage and rounds four independent 32-channel blocks at once. Both launches cap the grid at eight workgroups per compute unit as the prompt grows. Gate and down share a preparation buffer sized for the eight routed rows. The gate finishes reading the hidden row before the middle-row pack writes that buffer. [Activation preparation](publisher_expert_activation.cxx)

For sparse packets a subgroup loads each weight packet once and reuses it across up to eight live assignments, with an FP32 accumulator per row. GGUF NVFP4 pairs adjacent output columns. GGUF Q8 and both publisher formats use one column per subgroup. A singleton goes straight from the router to the projection. Larger packets share an expert directory between gate/up and down. All four readers use the same BF16 pair reduction as the Qwen Q8 row projections. The GGUF readers and publisher MXFP8 apply a scale to the FP32 packet dot. Publisher NVFP4 scales the decoded operands and applies the activation peak and expert multiplier to the finished row. [Sparse panel traversal](expert_sparse.h) · [Publisher readers](publisher_expert_sparse.cxx)

Down projections return to token and choice order. Each lane accumulates eight BF16 results in FP32 and rounds the sum once. The GGUF specialization loads the eight router gains. The publisher specialization sums values that already include those gains. A workgroup owns 64 consecutive channels, giving a single token 36 independent workgroups. Larger packets reuse the resident grid. [Output reduction](expert_mix.cxx)

For `n` live rows, the plan holds 128 temporary counts and 128 lists of up to
`n` packed row/choice indices. The public work list starts at word
`128 + 128 * n` with the panel count. A ten-word panel contains the expert
ID, its number of occupied rows, and eight packed indices. Reserving
`128 + n` panels covers all eight assignments per row plus per-expert
rounding. The empty and single-token paths leave this storage untouched.

The recurrent core combines the current layer's residual mixture with a
message from the previous pass. Each loop controller projects their
independently normalized concatenation to 64 values. The two F32 mixture
buffers store 2,304 channels and an aligned four-float trailer per token.
The first trailer value holds the inverse RMS. The projection reads the
original `[64, 4608]` checkpoint tensor. The scalar and matrix entries
receive the same live row count. Exactly one runs for a nonempty input.
The panel projection shares each weight row across up to four tokens. A
target with native wave32 matrix fragments switches to 16-row tiles for
packets of at least 48 tokens and shares activations across neighboring
rank columns. Other targets run the panel projection at every length. Both
paths retain the separate FP32 reductions and inverse RMS values.

Two `[2304, 64]` matrices turn those 64 values into a gain and a forget
gate per channel. The output combines the original mixtures as
`(1 - tanh(forget)) * current + tanh(gain) * message`. Short packets split
each dot product across a subgroup. On longer packets a workgroup stages
both weight panels once and processes successive groups of 16 tokens. Each
lane computes four complete output elements. Both kernels use the same
live row count to select their work.

Each of the twelve recurrent layers has separate down, gain, and forget
matrices for attention, key, value, and feed-forward input. GGUF stores
these 144 matrices in F32. The publisher stores them in BF16, which the
same kernels widen as they load each coefficient packet. The cross-pass
queries are F32 in both checkpoints. One specialization selects the typed
parameter views and the corresponding loads at registration. [Controller bindings](controller_weights.loom)

The depth input command produces query, key, value, and feed-forward
inputs. In the first pass it normalizes the current depth mixture directly.
In the second and third passes it selects the controller weights for the
projection and mixes in the previous pass. Sliding attention computes the
current mixture once and shares it across all three projections. Full
attention uses a separate query row and normalization for each. The
controller releases its rank and blended-row buffers after publishing a
BF16 projection input. [Depth input command](target_depth_input.loom)

The publisher stores the learned normalization gains in BF16. GGUF stores
them in FP32. The model command binds the gain and selects a kernel with
the matching element type. Both use the same normalization helper, which
multiplies the FP32 channel by its gain before rounding to BF16. Per-layer
and final depth queries stay in FP32. The publisher numbers attention queries
starting at the second layer, where the first learned depth mixture occurs. [Depth weights](depth_weights.loom)

DSpark consumes target features from visits 5, 23, 41, and 48. Each committed
token supplies four 2,304-element BF16 rows. A learned four-way softmax mixes
those rows for each of the three draft attention layers and the recurrent
vocabulary head. Each consumer has its own RMS normalization weights.

Each draft attention layer projects its mixture into 1,024 keys and 1,024
values using original Q8_0 weights. On RDNA 3 and 4 with 32-lane waves,
four or more live rows share a 16×16 matrix tile. Four waves split the
K32 records and combine their FP32 partials before rounding each output to
BF16. Shorter batches use subgroup dot products. The portable row path
also serves Vulkan, where each pair of products can be evaluated in FP32.
The projector can read one matrix or concatenate two with separate byte
origins, including a split inside a tile. A split at the full output width
selects a single matrix.

Each draft layer stores 2,048 BF16 key and value elements per token. The
middle layer keeps them in the token's shared physical page. The other two
layers keep their sliding histories in the resident endpoint. All three
rotate keys using logical positions. On a fork, the child reads its parent's
committed window until its first append copies the still-visible positions
into the child's writable ring. Seven extra positions preserve the committed
window when the verifier rejects the tail of an eight-position block.

DSpark starts an eight-position block with the embedding of the last accepted
token followed by seven copies of its learned mask. Each of its three layers
combines the block with that layer's committed context. All eight tentative
positions can attend to each other. They stay private to the round while the
target decides how many proposals to accept.

The model config `inkling.draft.history.window` bounds how many committed
positions the middle DSpark layer reads per request. It defaults to
1,048,576 positions, which covers the full context. For example, setting it to
`8192` trades some proposal acceptance for a smaller history read on long
conversations. The target still verifies each guess against its full
context. The paged cache retains the history required by the target.

The packet packs participating requests together. Its length table contains
one committed prefix length per participant followed by the corresponding
resident session IDs. Attention uses those IDs to locate each reader's page
map and recurrent endpoint.

The target saves its final eight recurrent rows to the writable endpoint.
When a request drafts again, its first position identifies the endpoint
holding the last accepted row. A fresh fork reads the parent's row. A
resumed request reads its own. The proposal packet gathers this row and
the last accepted token once for each participating request.

Each KV head serves three query heads at all eight tentative positions.
On wave32 targets with native matrix fragments, two subgroups share a page
of sixteen keys and values across those 24 queries. Each probability uses
a BF16 term and its rounding remainder, with FP32 accumulation. The
portable schedule assigns one tentative position to each subgroup.
Long histories split a bounded set of partials among their active owners.
Each partial supplies its maximum score, denominator, and weighted values
so the merge produces one softmax over the complete window.

The `commands` and `commands_lora` libraries expose the same two entry
points. The LoRA `@propose` entry takes an additional parameter scope
for the two embedding factors and reads `inkling.lora.scale`. Both run
the same three trained blocks and recurrent scorer. Each epoch supplies the live owners,
their maximum proposal depth, and the number of spans that need sampling.
The seven recorded steps use those counts to skip work and reuse scratch.

The target and DSpark share one vocabulary matrix. The checkpoint binding
selects the GGUF Q8_0 rows or the publisher's BF16 rows, together with their
matching projection. Target sampling uses soft-capped FP32 logits. A proposal
starts from uncapped BF16 scores and adds a trained 256-coordinate correction.

During preparation, the target matrix projects the drafter's learned
hidden-output weights and FP32 bias once. Each of the 200,058 tokenizer IDs
gets a contiguous BF16 rank row and a BF16 bias. The 966 padding rows in the
checkpoint have no token IDs. Repeated proposals reuse these tables and the
original target weights. [Vocabulary weight binding](vocabulary_weights.loom)

The recurrent step conditions each proposal on the preceding token. The
joint projection reads the committed target feature once per output
coordinate and applies it to all live proposals. It adds each proposal's
own hidden contribution in FP32. At step zero the recurrence reads the
target anchor and starts with zero state. Subsequent steps read the prior
selection and its BF16 state. Each step produces the state for the next
proposal and a separate latent for vocabulary scoring.

The greedy scorer needs both the winning token and the runner-up score to
decide whether to propose another token. During preparation, the model stores
one conservative BF16 row length alongside each learned vocabulary bias.
At proposal time, 64 interleaved vocabulary shards each nominate a token from
the base scores and bias. Rescoring these nominees gives a lower bound on the
runner-up. The row length bounds the correction for every remaining token,
including tokens that could tie that runner-up.

With one greedy owner, the vocabulary scorer reads a full coefficient row
only when its bound reaches that runner-up. With several owners, a subgroup
shares the same word coefficients across up to four recurrent states.
Each vocabulary shard returns its winning score, the lowest word ID with
that score, and its runner-up. A tie contributes two scores to the ranking.

The margin between the two highest scores estimates the chance that the
target will accept this guess. The selector multiplies that chance by the
probability of accepting the preceding guesses. It shortens the offer
when the extra expected tokens no longer pay for another verification row.
Several decoding requests share the cost of one verification packet and
each keeps its first guess. When a longer prompt shares the packet, the VM
has already accounted for those rows in the depth it assigns each request.
Only the target decides which tokens to return.

Once the drafter has selected each prefix, it packs the kept guesses in
front of the following inputs. The packet can also contain prompts or
externally supplied guesses. A forward copy preserves those inputs when
the ranges overlap, so verification uses the same token buffer throughout.

The proposal packet begins with the owner count, maximum depth, and span
count for the sampling launch. When every request is greedy, that launch
has zero spans and the scorer leaves the base rows untouched. When any
request samples, the launch covers every span. The scorer writes each
corrected BF16 logit into its packed base row, and the sampler reads the
complete distribution for each request that needs it. Completed positions
and inactive sessions keep their previous contents in both modes.

The target scores only the hidden rows that need a next-token decision. Each
selection names a hidden row and the slot that will receive its token ID.
For 16 spans with up to eight decisions each, the vocabulary projection
reuses space for 32 rows even if the prompt has thousands of tokens. Greedy
selection and any request-seeded sampling finish before the next window
overwrites its logits.

Target verification and the trained drafter use the same categorical sampler
as Qwen. A request's seed and absolute prediction position identify its draw.
The target reads FP32 logits from the current vocabulary projection and writes
IDs in prediction order. The drafter reads BF16 logits from its packed score
rows and writes IDs in proposal order. A prompt takes its draw after the
last input token. A verifier takes one after each input it scores.

For `n` active sessions the depth buffer holds `n` proposal counts followed
by `n` offsets into the packed proposal features. A session can use zero
through seven positions. Its FP32 projection results, BF16 states, and
latents occupy the same seven row slots throughout a round. The selection
pitch is one token for anchors and the caller's row pitch for later steps.

The three trained transformer blocks share one command. A drafting session
uses one anchor and up to seven guess positions. The command sizes temporary
storage from the epoch's token and span capacities, so the resident session
directory can grow without recompilation. Its caller reads the live session
count once per epoch and passes it to the transformer. Final normalization
writes the live guesses in session order for the vocabulary projection.

The VM packs each epoch from the live text plans. A prompt reserves its
known input rows before the VM shares spare verification positions among
generating sessions. Each resident session tracks how often its trained
prefix reaches a third accepted token. Rejections shorten future offers.
Each request probes every sixteen trained verification rounds, so traffic
from earlier requests cannot shift its probe schedule. When two to
sixteen sessions can all draft, the VM shares 32 target rows among them.
With eight sessions, each can verify an anchor plus three guesses. With
sixteen, each can verify an anchor plus one. Remainder rows go to the first
eligible spans. Each session's learned depth and remaining output credit
bound its offer.

The target returns one feedback record for each span in the epoch. A prompt
span consumes all of its input and can request a single next token. On a
verification span the target compares its predictions with the consecutive
offered words. It emits the matching prefix and the first correction, or one
bonus token after a complete match, up to the request's credit or EOS. The
three counts in each record distinguish consumed inputs, emitted words, and
proposals presented for verification. The latter includes lookup candidates.
The VM updates trained forecast confidence only when the drafter supplied the
proposals.

Preparation binds the target and drafter from the card's `model` and
`draft` parameter scopes. The proposal borrows the target's embedding,
normalization, and vocabulary weights through distinct checkpoint bindings so
they retain the same placement as in the target command. The LoRA variant
also supplies a binding for the two embedding adapter tensors. Both variants
use the same host preparation and resident layout. Increasing the session
capacity preserves existing requests' draft confidence and sampler seeds.
The first epoch in a new device arena folds the draft projection for later
epochs to reuse.

The encoder requests a proposal only for spans that can run the trained head.
The target can also verify guesses supplied by token lookup. It writes one
feedback record per submitted span. Dispatch returns the target work ticket.
The feedback transfer can finish while later work runs.
