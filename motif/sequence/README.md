# Sequence carriers

These motifs interpret sequence work records and retained-state coordinates
shared by model compositions. They expose the producer's layout directly;
allocation, publication, request scheduling, and completion ownership stay
with the composition. They contain no launch, target, or configuration choice.

[Cache indexing](cache.loom) maps logical token positions to a contiguous cache or a pool of 64-token pages. Masking and rotation use the original logical positions.

[Prefix transfers](prefix.loom) copy the populated portion of each pitched
state plane. The caller supplies the source and destination pitches, valid
length, and worker count. Workers transfer disjoint 16-byte spans and leave
the unused part of each plane untouched. The [transfer test](prefix_test.loom)
checks both plane tails against independent byte copies.

[`qwen3_8/`](qwen3_8/) carries the packed epochs, token/media records, and
retained row/page coordinates shared by the dense Qwen3.8 and Flash-Next
programs. Its layout is a concrete model-family contract, not a universal
serving protocol.
