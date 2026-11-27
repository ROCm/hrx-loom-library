# Qwen3.8 sequence carriers

The dense and Flash-Next models share sequence records and continuation logic
while retaining separate numerical programs and scheduling. This package
interprets caller-owned token/media records, epoch descriptors, packet geometry,
and retained-state origins. It allocates no storage and chooses no target or
configuration.

Causal position, source position, packed-token ordinal, resident identity, and
selected-output ordinal are distinct coordinates. Packet capacity is independent
of resident count. Accessors preserve those distinctions across ordinary and
media inputs, page mappings, forks, and compacted continuations; field layouts
and bounds live beside their declarations.

`qwen38_epoch_token_extent(epoch, capacity)` reads the upper bound on packed
token indices from the three-word header. For example, keeping slots 0–2
and 5–6 of a seven-token epoch leaves an extent of seven. Together the two
spans cover five tokens. Each descriptor supplies its own start and length.
The same reader handles full, partially filled, and empty allocations.

Span workers divide a caller-supplied budget across heads, rows, and descriptors.
Each worker keeps its descriptor while processing multiple rows, then advances
to its next span. The sampled token extent bounds admission; descriptor counts
bound actual access, including accepted spans with gaps. Empty epochs launch
no workers. Deployment capacity and the queued-worker budget remain caller
policy, and kernels retire collective scratch before reusing it for another row.

Paged lookup uses 32-bit page IDs and signed native token indices. Its physical
extent is a whole number of 64-token pages, up to 2,147,483,584 tokens; this is
an address representation bound, not a model default or resident allocation.
The serving allocator supplies the actual extent from backing capacity, while
the trained per-session context remains a separate model constraint. Byte
addresses widen before scaling, so planes and individual accesses can cross
4 GiB without widening the page map or token coordinates.

Epoch metadata and retained origins stay immutable until queued consumers
retire. The producer publishes page mappings before use and gives writers
storage that cannot overwrite a live anchor. Continuation then advances the
caller-owned packet, preserving original feature offsets and first-result
identity even when source and destination records overlap.

Proposal finalization can shorten each reserved candidate prefix before target
verification. A single producer compacts those ordered intervals in place and
keeps token coordinates, selected-output coordinates, and output identities
consistent. Feature payloads, resident rows, and source positions remain fixed;
already packed payloads require no copy.

The [checks](test/) compare complete records with independent expectations.
[Component authoring](../../../docs/component-authoring.md) explains the shared
dependency and verification workflow.

Accepted-token vocabulary records retain a common prefix, all control IDs,
and a bounded first-use table for rare IDs. Membership and recent misses
advance only when the target publishes accepted inputs. Request storage owns
the record, so forks and checkpoints preserve its identity and rejected
proposals never teach it. Dense and Flash-Next compositions supply their own
record offsets and input extents; the representation owns no allocation.
