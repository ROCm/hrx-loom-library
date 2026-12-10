# Qwen numerical leaves

These leaves bind checkpoint layouts, model geometry, and launch ABIs to shared
format, tensor, and sequence algorithms. They own explicit storage and
target contracts; model commands own complete layer ordering and intermediate
lifetimes. A projection's packed representation and rounding boundaries remain
part of its contract when selecting a native matrix implementation.

The BUILD providers separate the numerical ownership boundaries. A consumer
names the families it calls; there is no aggregate numerical provider.

| Provider | Contract |
| --- | --- |
| `attention` | Query/key preparation, paged or contiguous history traversal, and partial-state merge. |
| `gdn` | Recurrent state, span traversal, and accepted-prefix replay. |
| `linear` | Model-shaped quantized contractions, panel staging, and split reductions. |
| `normalization` | Row normalization, activation, and residual publication. |
| `embedding` | Token or immutable image-feature inputs expanded into residual rows. |
| `generation` | Device-resident token publication and generation control. |
| `mtp` | NextN input pairing and accepted hidden-carry transitions. |
| `dflash` | Target feature capture, draft attention/convolution, candidate selection, and private proposal state. |
| `output` | Vocabulary projection, sampling, and selected-output ownership. It consumes the normalization provider. |

These providers stay model-local because they bind checkpoint geometry and
storage contracts. Their shared motif and kernel dependencies own reusable
algorithms. Splitting the providers does not add dispatch boundaries or change
their arithmetic. Existing tests link the required family directly; command
tests also name the composing program that owns ordering and intermediates.

Small Q5 projections use the shared GGML 16/32-row matrix family. The model
passes its physical stage capacity and weight order to the command adapter;
raw and channel-eight operands share the same contraction. The shared kernel
owns staging, native matrix fragments, and output publication. Wider model
schedules also use the shared packed-code accessor, so their physical Q5
interpretation remains identical.

In gated-delta prefill, the wave32 Q5_K projection writes eight adjacent
channels per lane. The wave64 Q4_K and Q6_K projections in attention and
drafting write four. Each passes its native accumulator strip to the
same tensor store, which transposes it into token-major output and clips
the final tile. Q6_K can add directly to the existing residual. Wide
channel tiles divide their subgroups into rounds to share four scratch
slots.

The narrow alpha projection retains seven aligned K partitions and its ordered
reducer. Four subgroups share each decoded panel; their width determines the
staging stride, matrix carrier, and publication packets. Each partition owns
one 32x48 F32 plane, so changing subgroup width leaves the command's partial
storage and subsequent reduction unchanged.

The wider Q6_K and Q8_0 projections share one signed-weight contraction.
Four, eight, or sixteen subgroups retain the existing C64/T64, C64/T128, or
C128/T128 panels. Subgroup width determines accumulator carriers, staging
strides, and publication packets while the decoded panels and F32 recurrence
remain unchanged. Whole and partitioned Q6 contractions use the same range
body; command selection retains the tuned split preference. The matrix motif
owns native operand layouts, so these entries inherit the execution target.

Narrow RDNA Q6 projections use the shared GGML F32 register panel. A wave64
worker retains decoded weights and sixteen activation rows across a 512-value
K panel, with 40 KiB of reusable workgroup storage. The queue's execution-unit
count bounds the worker grid; each worker traverses any remaining logical
tiles. Query/key projections use this path through 32 live rows. Residual
projections use it through 16 rows and retain the matrix schedule above that
crossover. Other targets retain their matrix providers. The enclosing command
samples the live count once and forwards it through the layers, allowing all
indirect launch counts to share one device producer.

DFlash attention assigns a workgroup to a query and a 128-channel head. Its
subgroups traverse disjoint keys. At 32 lanes, a lane reads four adjacent
channels and eight subgroups share a workgroup. At 64 lanes, it reads two
channels and four subgroups share the group. The JIT specializes the vector
loads, key stride, and scratch size from the target's subgroup width.

Four/eight-row DFlash projections bind the shared Q4_K and Q6_K F32 panel
templates to 512-workitem wave64 kernels. Every raw weight packet serves the
complete row bank, and K1024 activation panels serve 64 Q4 or 48 Q6 channels.
The same Q6 bank handles eight-row target down projections. Four-row target
down projections retain their separate channel distribution. The launch
adapter caps queued work at eight groups per execution unit; channel traversal,
tail masking, and arithmetic remain in the shared motifs. Native command
selection preserves the other targets' matrix and cohort providers.

Wide RDNA gate/up prefill calls the shared paired Q5_K/F16 kernel directly.
Each tile covers 128 channels and up to 256 live tokens. It stages K64
operands in 64 KiB of workgroup memory and writes the fused SwiGLU result
directly to the down projection. The model supplies weights in groups of
eight channels and the live token count. The shared kernel checks numerical
accuracy and tile boundaries. The model checks its in-place preparation
followed by consumption.

Query and key preparation share a 256-channel head transform in decode and
prefill. The workgroup reduces the full head's sum of squares, then each lane
applies the shared weighted RMS to its own channel. The first 64 lanes exchange
partners 32 channels apart for rotary position encoding. The other 192 carry
their normalized values straight to the output. The caller supplies each
pair's text or media position independently of where the key is cached.
[Query and key preparation](attention_common.loom)

Attention separates preparation, cache publication, history partitions, and
merge. Four subgroups share each 16-query by 64-cache-row panel. Their actual
width determines the staging stride, fragment carriers, score packets, and
output channels per lane; the entries inherit the execution target. The
softmax tile retains each lane's score packets across its maximum and sum
reductions and publishes probabilities in the shared transposed layout.
Before traversal, each prefill subgroup stages a query row in contiguous
packets sized from its width.
Prefill and split decode retain their native F32 accumulators across history
tiles, using the existing F32 product panel to broadcast row scales and then
publish the final result. The matrix motif returns an updated accumulator;
the caller owns its lifetime, storage, and synchronization.
Contiguous, paged, and split attention use that same ownership contract.
Q/K/V and probabilities remain F16, while native products and online
numerators stay F32 through normalization or partial-state publication. The
paired-query split path retains its native accumulator fragments across
history tiles; its merge consumes the same F32 partial-state layout.

Gated DeltaNet retains each 128-key state column across its complete token
span. Four adjacent lanes share a column and call the shared tensor delta-rule
motif; the model owns normalization, decay, reader selection, and publication.
Four workgroups per execution unit traverse the logical span/column tiles,
keeping the grid bounded as concurrent requests increase. Span and tile
coordinates advance separately, so large span capacities cannot overflow a
flattened work count. Capture and accepted-prefix replay keep rejected
proposals from advancing committed history.
The output head and predictors preserve request-owned policy and accepted carry.

The output-head contraction lives in the shared Q6_K/Q8_1 x4 panel kernel
family. Its model-local leaf adds device-controlled live rows and vocabulary
extent. The rare/control table uses the same packed-block arithmetic while
sharing each selected weight row across an owner's proposal positions.
Greedy and sampled partial selection receive explicit logical
row/tile coordinates, allowing their groups to stride under the composition's
budget while preserving tie-breaking, excluded tokens, and output ownership.

The [program overview](../README.md) explains model-wide ownership.
[Component authoring](../../../../../docs/component-authoring.md) covers
production dependencies and test separation.
