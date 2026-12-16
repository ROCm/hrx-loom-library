# Sequence carriers

These motifs interpret sequence work records and retained-state coordinates
shared by model compositions. They expose the producer's layout directly;
allocation, publication, request scheduling, and completion ownership stay
with the composition. They contain no launch, target, or configuration choice.

The [attention tile classifier](attention_tiles.h) reads the packed token
records selected by its caller. Two adjacent rows belong to a run when they
are active, name the same resident, and carry consecutive absolute positions.
This can join two spans, or split one span after a caller filters its rows.
For example, a run covering positions 11 through 34 has a partial tile at
11, a full tile at 16, and another partial tile at 32. A run of eight rows
goes to individual attention instead. A single workgroup reads the records
and compacts the three lists in row order. The caller can include inactive
rows in the individual list to clear their outputs, or stop emission at the
live batch length when the physical buffer has padding.

A prefill kernel can process several full tiles from one resident together.
`classify_tile_runs` records the complete tiles on either side of each full
tile in its four-byte entry. For example, a run covering absolute positions
9 through 64 has full tiles at 16, 32, and 48. Calling `tile_run(entry)` on
the middle one returns its physical row and one neighbor in each direction.
A layer can choose its tile width directly from the list, even when a
scheduler span ends inside the run.

Models that group full tiles and also dispatch partial attention use
`classify_tile_worklist`. For a run covering positions 11 through 47, it
publishes one partial entry for positions 11–15 and two full entries at 16
and 32. Each full entry identifies the neighboring full tile. All three
entries come from the same classifier dispatch and occupy four bytes each.

A partial-tile consumer can use `classify_tile_spans` to receive its row extent in the same four-byte list entry. The classifier already knows where the resident’s consecutive positions end. All layers read that result. A workgroup compares its tile index with `tile_count` and calls `tile_query` for each of the 16 query columns. Every column receives a valid physical row for cooperative computation. Its `active` flag controls the output store. For a run starting at position 18 and ending at 26, columns 2 through 10 may publish. If the same resident resumes at position 29 after a gap, that row belongs to a separate dispatch. [Worklist interface](attention_tiles.h) · [Executable ownership example](test/attention_tiles_test.cxx)

When the grid encodes the padded row capacity exactly, the kernel can recover
the row stride from the grid. For example, a caller with 80 padded rows and
16 rows per workgroup launches five X workgroups. The kernel uses that count to
shape its row views.

```loom
%groups = kernel.workgroup.count<x> : index
%rows_per_group = index.constant 16 : index
%padded_rows = index.mul %groups, %rows_per_group : index
```

With four workgroups per 16 padded rows, the launch has 20 X workgroups and
each group uses four in the same calculation. The tile list supplies the live
rows in either schedule. Keeping the padded extent in the launch workload
lets the service reuse one native kernel as capacity changes. A capped grid
or a grid rounded up from the live count loses information about that count.
Such a kernel takes the missing extent from the worklist or an argument.

Gated DeltaNet replay reads adjacent QKV, alpha, and beta planes for each
recurrent layer. Each is a row-major matrix with the producer's physical row
capacity. With two rows of 16, 4, and 4 bytes, the second layer starts its
planes at bytes 48, 80, and 88. A producer can bind those ranges as its
projection outputs and reuse them after a partial acceptance. The
[plane layout](gated_delta.loom) takes row widths in bytes so BF16 and F32
projections use the same layout calculation.

The Qwen recurrent kernels use a [tiled span grid](span_grid.loom) to visit
their state columns with a bounded number of workers. Each worker splits
its ID and stride once, then advances a pair of span and tile coordinates.
With 192 tiles per span and 256 workers, worker 191 visits `(0, 191)`,
`(2, 63)`, and `(3, 127)`. Each coordinate fits a native index even when
the total tile count exceeds its range. The caller supplies the tile shape
and worker budget.

Inkling and Qwen publish one five-word directory entry per resident. It holds
the byte origins of the anchor, writer, and K/V storage, the fork position, and
the byte offset of the resident's page map from the start of the directory.
For example, a resident forked at token 80 reads the anchor at position 80,
writes its successor to the writer, and reads the writer at 81. A resident
with a single endpoint uses the same origin for both. Kernels receive the
origins directly and apply their own layer offsets and tokens per page.
The [Loom accessors](resident.loom) and [C++ interface](resident.h) share the
directory published by the [text storage program](../../program/text/resident_storage.loom).

[`sequence_publish_verified_prefix`](verification.loom) reads an anchor followed
by proposed token IDs and the target's draw after each input. It writes into
the caller's output view. Given proposals `A B C` and draws `A B X`, it
publishes `A B X` and returns three. The caller can commit the state computed
from the anchor, `A`, and `B`, then use `X` as the next input. When all three
proposals match, the fourth target draw supplies a bonus token if there is
output credit. An EOS draw ends the prefix immediately. Dense token arrays and
interleaved records both expose the token ID in the first word of each row.

[`qwen3_8/`](qwen3_8/) carries the packed epochs, token/media records, and
retained row/page coordinates shared by the dense Qwen3.8 and Flash-Next
programs. Its layout is a concrete model-family contract, not a universal
serving protocol.
