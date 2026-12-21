# Tensor numerical motifs

These motifs provide numerical building blocks for model programs: tensor
contractions, attention, normalization, sampling, and elementwise transforms.
They operate on caller-owned values and storage. Composition owns model shapes,
parameter identities, launch geometry, concrete targets, and storage lifetimes.

The reuse boundary is an arithmetic or storage contract. A scalar transform can
be fused into a larger program; a cooperative contraction can retain panels and
accumulators before a separate publication step. Different rounding boundaries,
layouts, or aliasing rules remain explicit even when two operations implement
the same mathematical formula. Each source documents those contracts beside
its public declarations.

Target-neutral algorithms coexist with native fragment implementations. A
fragment provider names its required subgroup and external target contract;
the composition leaf supplies the concrete binding. Storage and synchronization
remain explicit, so linking a motif introduces no hidden allocation, dispatch,
or model-wide configuration.

Use `expert_routes` to group selected experts for a tiled contraction.
`expert_cache` can place those same selections in a smaller device bank
before either grouped or direct contraction. Gate, up, and down share
a physical expert ordinal. Each keeps its own packed stride, including
any per-expert scales. The caller owns dispatch ordering, placement of
the source banks, and the cache budget.

The gated-delta update retains a 128-key state column in four adjacent lanes.
It accepts normalized query/key fragments and explicit decay/update gates,
returning the updated fragment and column output. Callers retain the state
across their token loop and own loading, output scaling, and publication.

`attention.decode_256_f16` attends one query to a nonempty prefix of F16 keys
and values. Sixteen partitions consume different positions, then combine their
weighted sums in a common softmax scale. A 256-thread workgroup returns one
F32 output channel per thread using 16 KiB of scratch. Callers supply the
head offsets and independent key and value pitches, so they can share KV
heads or interleave the two planes. Gating and output layout belong to the
caller.

The categorical sampler shares rank selection and a counter-based draw across
text and audio. `sampling.categorical_f32` computes nucleus mass among the
top-k candidates and includes the candidate that reaches the threshold.
`sampling.categorical_full_nucleus` measures mass across the full vocabulary
and intersects the rank cap with the candidates within that probability budget.
Both retain the highest-ranked candidate. A seed and an absolute position
identify each draw independently of its row in a batch.

The [test package](test/) owns independent oracles and bounded workloads.
[Component authoring](../../docs/component-authoring.md) covers dependencies,
source/test separation, and the shared verification workflow.

A 32-thread workgroup can select up to sixteen experts from a row of up to
512 finite scores with `selection.topk_row_f32`. It reads the row once and
returns scores and column IDs ordered by descending score and increasing ID.
The same selection handles tied routers and short rows. The caller owns the
input byte offset, both result spans, and any subsequent softmax.
[Row selection](topk_row.loom)

Routed experts use a compact table shared by the gate, up, and down
contractions. One workgroup ranks each token's selected experts and publishes
one or more records per occupied expert. A record retains the original token
and rank for every row, including the last partial tile. Callers choose the
tile height and allocate the table from the same bound used by its producer.

Causal prompt attention processes sixteen queries from one packed span together. Q, gate, output, key, and value can occupy separate matrices or separate columns of the same row. Each model locates its heads and spans. The shared tile owns causal masking, online normalization, and matrix accumulation. A gated model supplies either raw logits or evaluated gate factors. [F16 prompt attention](attention_prefill.loom)
