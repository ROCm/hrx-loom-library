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

Use `tensor.matrix.stage_rows_f16` when a workgroup needs a rectangular panel of keys, values, or matrix inputs. Pass the first physical row and column after resolving any pages. For a 16-row panel with nine live rows, the workers copy nine rows and write positive zero into the other seven. Padding at the end of each destination row keeps its previous contents. The caller chooses how many adjacent elements to move per transfer and how many transfers to unroll. It places the barrier where another worker first reads the panel. [Cooperative F16 panel copy](matrix_copy.loom)

A workgroup normalizing one row can give each lane’s partial sums of squares to `normalization.biased_mean_square_f32`. It reduces the full row and returns its mean square plus epsilon. Inkling accumulates separate products and sums for its vocabulary embeddings. Qwen Flash-Next uses fused multiply-add for its draft predictor. Each model takes the inverse square root with its own math permissions. [RMS statistics](rms_statistics.loom)

When a kernel already has the row’s sum of squares, `normalization.weighted_rms_f32` applies it to a register packet and its channel weights. Pass the reciprocal of the full row width once, even when a lane owns just one or four channels. A 128-channel head uses 1/128 with either packet size. Qwen 27B passes its per-channel gate logits to `normalization.weighted_rms_silu_f32` and receives the gated F32 packet. It can store that packet directly or round it to F16. Flash-Next uses the weighted packet with its own sigmoid gate before rounding to BF16. [Weighted RMS](rms_statistics.loom)

For an embedding that feeds both a residual stream and a weighted, RMS-normalized stream, each lane passes its retained packet and the inverse RMS to `embedding.publish_row_and_rms_f32`. It writes the original F32 channels and their normalized, channel-weighted values in one pass. The caller can decode a vocabulary row or supply a projected image row before publication. [F32 embedding publication](embedding_publication.loom)

For a recurrent projection with four causal taps, select the token’s span and pass its input, saved history, weights, and output views to `convolution.causal_silu4_f32`. The first token of a fresh span sees three zeros. A continuation sees the three saved samples in chronological order. Each call owns its output row, so forks can share their reader’s history before publishing to separate destinations. The accompanying `channel_workers` function sizes the channel axis for the same device traversal. [Depthwise convolution](causal_depthwise.loom)

For rotary attention with a common phase per channel pair, pass the two F32
values, cosine, and sine to `attention.rotary_pair_f32`. The caller chooses
where to round. Inkling rounds the normalized channels to BF16 before rotation,
while Qwen DFlash2 retains F32. A workgroup holding two channels per lane can
compute its head's inverse RMS with `normalization.rms_inverse_pair_f32`.
Both operations work on values already in registers.
For a checkpoint that defines phase as an F32 angle in radians,
`attention.rotary_phase_f32` returns its cosine and sine. It reduces the angle
before native trigonometry so fractional turns survive at long positions. The
tested range extends to 262,144 radians in magnitude.

For streaming softmax, `softmax.rescale_f32` returns the common peak and the two factors that express both inputs relative to it. Inkling uses these factors when a token joins its running weighted sum. Flash-Next initializes every split peak to the lowest finite F32 value. It can pass the larger of two split peaks straight to `softmax.merge_at_f32`, both when reading from workgroup memory and in the final dispatch. An already known peak for a whole group can also serve as the origin for each pair. [Softmax](softmax.loom)

A kernel that already has scores and value packets in registers can use `softmax.accumulate_f32` for any panel length and channel count. It rescales the prior state to the caller’s finite peak, then adds each row’s mass and weighted values in F32. Flash-Next supplies four selected keys at once. A masked caller supplies a score of negative infinity and zero values for excluded rows. An empty panel just rescales the prior state. [Register-panel accumulation](softmax.loom)

A matrix kernel that has already published F32 scores can call `attention.softmax_tile_f16` once per tile. Both views use [key, query] coordinates and can have different row pitches. For example, a subgroup can update four query columns starting at column 8 of a 64-key tile. With 35 live keys, it writes zero weights for keys 35 through 63. Each query can end earlier at its own inclusive position. Columns outside the packet retain their contents. A 16-key tail uses the same views and writes just its first 16 rows.

Carry the returned F32 peak and mass into the next tile. Multiply the prior value accumulator by the returned scale before adding the new probability–value product. An empty scheduled range preserves the incoming peak and mass and leaves the probability view untouched. A positive tile with zero live keys publishes zero weights throughout its rectangle. Only the published weights round to F16. The caller owns synchronization and chooses how the value product treats excluded cache entries. [Causal softmax over a score tile](attention_softmax.loom)

A subgroup processing one scaled query can use `attention.decode_tile_f16` for 1, 2, 4, 8, 16, or 32 contiguous F16 cache rows. Each of the 32 lanes owns a packet of channels. The lanes reduce each dot product, compute its exponential on the lanes that own the score, and share the weights across the head. The caller supplies the logical position and visibility interval separately from the two physical cache views.

A 512-channel head can give each lane 16 channels and visit a 16-position physical page in four tiles of four rows. A 256-channel head can visit all 16 rows in one tile with eight channels per lane. `attention.decode_page_f16` supplies that 16-row specialization for any channel width. If the page starts at 48 and the causal window ends at 51, only positions 48–50 contribute. The unoccupied slots can contain values left by another session, including NaNs. [Decode tiles and pages](attention_decode_page.loom)

Workgroups can divide a window by assigning each aligned tile to one split. For example, split `s` can visit tile `s`, then `s + split_count`, relative to the tile containing the beginning of the window. With 16-row tiles, each workgroup owns whole pages. For the visible interval `[12, 33)` and four splits, the first three splits consume positions `[12, 16)`, `[16, 32)`, and `[32, 33)`. Each page is fetched by one split per query head. The fourth split produces an empty partition with peak `-inf`, zero mass, and zero channel sums. A reduction tree can join the splits in any grouping with `softmax.merge_f32`, including two empty splits. [Partition merge](softmax.loom)

When several queries attend to one KV head and window, `attention.decode_queries_f16` reads the keys and values once per subgroup. A subgroup that owns two 256-channel queries supplies a `2x8` vector of scaled query channels per lane, two peaks, two masses, and a `2x8` vector of weighted values. It carries the three returned vectors into the next tile. For a different loop order, `attention.load_decode_f16` returns the register panel and `attention.decode_rows_f32` applies a single query to it.

The register panel accepts 1, 2, 4, 8, 16, or 32 readable positions. At any of those lengths, a 128-channel head gives each of the 32 lanes four channels, and a 256-channel head gives it eight. Shorter panels keep fewer values live per lane and require more loop iterations over long histories. The page map, request length, and sliding-window bounds stay with the caller. Either end of a window can fall inside a panel. [Grouped decode](attention_decode_registers.loom)

Consecutive tokens in a verification pass share a KV head but can see different ends of the same page. `attention.decode_query_ranges_f16` accepts one pair of logical bounds per query. For positions 40–43, four tokens can pass ends 41, 42, 43, and 44. The subgroup loads those four rows once. Each token accumulates only through its own end, even if a later row holds a NaN. Bounds can also describe a partially visible or empty partition. [Causal query ranges](attention_decode_query_ranges.loom)

For prefill, `attention.query_key_f16` scores 16 keys against 16 queries from query fragments already in registers. A caller with wide heads can use `attention.query_key_row_f32` to read one 16-channel slice at a time and leave registers available for the attention output. Each lane supplies a contiguous F32 row for query `lane % 16`. The motif rounds the required channels to F16 and accumulates in F32. Both forms take an independent key row and channel origin and return the same matrix, with one row per key and one column per query. The caller owns scaling, masking, and softmax. [Query and key scores](attention_query_key.loom)

When the same F32 query attends over several pages, `attention.pack_query_f32` rounds its channels to F16 once and retains the fragments in registers. For 12 query heads of width 128, pass the `view<[%rows]x12x8x16xf32>`, the row, the head, and the offset from `attention.query_lane_channel`. Packed requests and partial tiles can select a different row per lane. Pass the bank to paged prefill or to successive `attention.query_key_f16` calls. [Query fragments](attention_query_key.loom)

A dense cache with layout `[layer, K/V, slot, KV head, channel]` can use `attention.prefill.planar_f32`. The model supplies a view of the page IDs for one resident and selects the query row and head. For a 256-channel head, two adjacent waves can each own eight 16-channel slices while sharing a single traversal of the cache. The result carries the online peak, mass, and value numerators so the layer can normalize, apply its output gate, or combine partitions. [Planar prefill](attention_prefill_planar.loom) · [Executable example](test/attention_prefill_planar_test.loom)

With 16-position cache pages, `attention.prefill.paged_f16` runs the causal or sliding-window traversal. The caller supplies the page table, K/V views, register-packed queries, and the initialized key range. For a 128-channel head with 32-channel packets, four waves fill a 32-key panel. Three waves can fill it in two rounds, or six waves can score it while four do the loading. Each K/V packet is fetched once per workgroup. [Paged prefill](attention_prefill_paged.loom)

For example, let query heads A and B share a KV head. Four waves can visit the same history together. Waves 0 and 1 carry A and B at positions 0–15, and waves 2 and 3 carry A and B at positions 16–31. Each wave supplies its own query fragment and starting position. All four supply the same group bounds, 0 and 31. The second pair can see key 16 and the first pair cannot. Each query receives its own F32 peak, mass, and channel sums. Divide by the mass for a complete nonempty window. When splitting history across workgroups, combine their states with `softmax.merge_f32` before dividing. A fully masked range contributes a peak of `-inf`, zero mass, and zero sums. [Grouped queries and independent reference](test/attention_prefill_paged_test.loom)

The KV views carry the head count and memory strides. One kernel can address different numbers of interleaved KV heads at runtime. When one workgroup handles each KV head, `kernel.workgroup.count<x>` gives that extent directly. A kernel can likewise recover its padded row capacity from an exact tile grid and use its worklist to find the live rows. [Tile lists and launch shape](../sequence/README.md)

Workgroup order matters when several groups read the same KV head. For 32 query heads over four KV heads, a workgroup that processes two query heads needs four groups to cover one KV head. Launch `(tiles * 4, 4, ranges)` groups. At `(x, y, z)`, the query tile is `x / 4`, the KV head is `y`, and the first query head is `8 * y + 2 * (x % 4)`. Groups 0–3 along X can reuse the same K/V pages in cache while writing eight distinct query heads. The next four X groups move to the next tile. Z selects the independent history range. This order works for a single tile, a partial final tile, and long prefills.

A kernel that repeatedly attends over long histories can call `attention.prefill.paged_f16.scheduled` with a constant `true` first argument. For example, queries starting at position 4,096 with the whole prefix visible can consume keys 0–4,095 in 128 complete panels before the causal edge. Those panels omit per-position bounds and mask checks. An expired left edge or a partial final panel still gets the window checks. The ordinary entry uses a single, smaller loop and suits kernels where compile time or instruction space matters. Both schedules visit keys in the same order, stage each packet once, and return the same peak, mass, and numerators. [Paged prefill schedules](attention_prefill_paged.loom)

To share a 256-channel head across waves, give channels 0–127 to one wave and 128–255 to another for the same 16 queries. Each wave carries eight 16-channel query fragments and F32 numerators. The waves add their query/key scores before softmax, share the peak and mass, and each return their own output channels. Two query heads sharing one KV head can use four waves. With `key_tiles = 1` on the mapped entry, all four waves reuse each 16-key tile. A layer with six query heads per KV head can use six such pairs in one workgroup. [Partitioned and mapped paged prefill](attention_prefill_paged.loom)

For example, store 64 queries with 512 channels each in a channel-major `view<512x64xf16>`. Waves processing queries 16–31 all start at column 16. With four channel partitions, the wave for channels 256–383 uses `vector.fragment.load<rhs>` on eight 16-by-16 tiles starting at `[256, 16]`, `[272, 16]`, through `[368, 16]`. Each load produces the target's native fragment. The caller puts those eight fragments in the query bank in channel order. The next query tile uses the same channel origins at column 32. [Executable query packing example](test/attention_prefill_paged_test.loom)

For a workgroup with a tighter storage budget, `attention.prefill.paged_f16.tiled` takes a key-tile count before the prefix-schedule flag. Pass one tile to stage 16 keys or two to stage 32. For example, four query heads can share a 512-channel KV head across 16 waves. With one tile, each group of four waves reduces the score of the same 16 queries, and the whole workgroup reads each key/value packet once. The two-tile schedule amortizes the workgroup barriers over twice as many keys. Both schedules return F32 peak, mass, and channel numerators for each query. A caller with a different page traversal can pass the same one- or two-tile score bank directly to `attention.paged_update_f16.tiles`. [Paged prefill](attention_prefill_paged.loom)

The KV page size and compute panel can be chosen independently with `attention.prefill.paged_f16.mapped`. For example, a 32-key panel starting at logical position 48 spans two compact 64-position pages. With page IDs `[4, 1]`, it reads physical slots 304–319 and 64–79. The causal and sliding-window bounds still use logical positions 48–79. Residents can share a prefix by naming the same physical pages, and query heads in a workgroup share the staged K and V.

The caller supplies the logical page size and physical stride in KV positions, followed by the resident’s page count and table. A compact page uses the same value for both. With 16 positions per page and a stride of 32, logical position 19 on page 1 mapped to physical page 4 reads slot 131 (4 × 32 + 3). Passing the stride at runtime lets one kernel read both compact and padded pools. When K and V occupy adjacent planes in one allocation, the writer's physical plane extent gives the V origin. Counting whole pages loses any trailing reservation in the K plane. [Paged prefill](attention_prefill_paged.loom)

Head width, steps per wave, packet width, and workgroup size specialize together. The channel slices must cover the head exactly, the staging packets must divide it into 1–32 segments, and the X workgroup must contain complete groups of waves. Query counts, page mappings, and causal or sliding-window bounds can vary from request to request. A caller with its own cache traversal can pass complete scores and its channel origin directly to `attention.paged_update_f16`. [Paged softmax update](attention_paged_update.loom)

The mapped traversal takes an `extend_probability_range` flag. For long histories, pass a constant true when small contributions matter. One leading key and 16,384 keys with scores 18 below it give the tail about 0.025% of the total weight. Each individual tail weight rounds to zero in F16. The extended path multiplies weights by 16,384 in the exponent before packing the value-product operand. The F32 mass and channel sums carry that scale across panels and return in ordinary units, so direct output and split-history merges use the same interface. This extends the F16 weight range by 14 binary exponents. A weight that still rounds to zero follows native matrix arithmetic, including zero times infinity. A constant false selects ordinary F16 weights. [Paged prefill](attention_prefill_paged.loom)

Two layers can share this traversal even when they group heads differently. With 48 query heads over eight KV heads, query head 13 reads KV head 2. With 64 over eight, it reads KV head 1. Each layer supplies its own key and value views. A sliding layer with a 1,024-position window passes `history = 1023`. Query 1,031 sees key 8 and query 1,032 starts at key 9. A NaN at key 8 can contribute to the former query and must have no effect on the latter. A full-history layer can include key 0 in both queries. After normalization, the caller applies any model-specific gate. If an earlier kernel computed `softplus(logit)`, that value is the multiplier. [Window and channel checks](test/attention_prefill_paged_test.loom)

Each panel passes its peak, mass, and per-channel weighted sums to the next page. If a new page raises the peak by `ln(2)`, a prior mass of 3 and a prior channel sum of 7 contribute 1.5 and 3.5 before any new values are added. After the last page, dividing each channel sum by the mass gives its attention output. Carrying just that quotient would lose the weight of the earlier pages. [Worked two-wave panel](test/attention_paged_update_test.loom)

At a causal or sliding-window boundary, `attention.windowed_value_f16` accumulates a 16-key value panel into 16 query columns. Pass the F16 value and probability fragments already in registers, the F32 accumulator, and the first query's inclusive key interval relative to the panel. Each subsequent query advances both bounds by one. For example, `[-2, 0]` lets query 0 see key 0, query 1 see keys 0–1, and query 3 see keys 1–3. The motif masks the values before multiplication, so an excluded NaN in the cache leaves the sum intact. A kernel can use an ordinary matrix product for a fully visible panel and retain its own cache layout in both paths. [Windowed attention values](attention_window.loom)

When softmax has already zeroed the excluded probabilities, `attention.value_panel_f16` reuses one probability fragment across a bank of value channels. The cache loader can report whether its staged values contain a NaN or infinity. Finite values take one matrix product per 16 channels, including on the diagonal. If a panel contains a NaN or infinity, each query replaces only its excluded nonfinite values with zero. Finite channels keep the same matrix operands and rounding even when a neighboring channel triggers that path. Both paths update the same F32 numerator bank in registers. [Value panel](attention_value_panel.loom)

For a projection with one partial sum per lane, `tensor_sum_f32_lanes32` returns the F32 sum to every lane in each group of 32. When each lane owns several rows, pass the row count, logical lane, and vector of partial sums to `tensor.sum_rows_f32.lanes32`. Sixteen rows give lanes 0–1 the sum for row 0, lanes 2–3 the sum for row 1, and so on. Each stage halves the row bank while exchanging contributions with a partner lane. The caller chooses which lanes publish to memory.

When each lane needs all row scores, pass its own score to `tensor.gather_rows_f32.lanes32`. For eight rows, lane 7 receives the values from lanes 3, 7, 11, 15, 19, 23, 27, and 31, in order. Decode attention can compute a weight on its owning lanes, then distribute the weights for each lane’s private value channels. [Row gather](row_gather.loom)

A fused gate and up projection can gather token rows once in lane-dependent order and reuse them for both weights. For four rows, lane 8 owns row 1 and gathers rows `[1, 0, 3, 2]`. In general, slot `s` holds row `s ^ owner`. Pass those partial sums to `tensor.sum_rows_f32.xor_ordered`. Each lane gets the sum for its own row using the same addition order, and the reduction needs no lane-dependent selects. [Row sums](row_sum.loom)

For [greedy token selection](argmax.loom), each lane can scan its share of a vocabulary row with `selection_argmax_f32_pair`. Pass the lane winners to `selection.argmax_f32.workgroup` to get the maximum score and lowest token ID with that score. The result has the same two fields as the input, so a second workgroup can merge partition winners with the same operation.

Expert routers can keep scores in registers through selection and publish each winner once. For example, when a 256-thread workgroup owns 512 expert logits, thread `i` supplies the pair at `i` and `i + 256` to `selection_topk_striped_f32_workgroup`. With a count of ten, threads 0 through 9 receive the selected scores and IDs in rank order. The caller can apply its own mixing rule. A projection that finishes one row per subgroup can use `selection_softmax_topk_striped_f32_subgroup` to compute the full F32 softmax, rank its rounded probabilities, and normalize just the selected weights. The two orders of operations can pick different expert IDs when probabilities underflow to zero. Both resolve ties by lower expert ID. [Striped selection](topk_striped.loom)

Target-neutral algorithms coexist with native fragment implementations. A
fragment provider names its required subgroup and external target contract;
the composition leaf supplies the concrete binding. Storage and synchronization
remain explicit, so linking a motif introduces no hidden allocation, dispatch,
or model-wide configuration.

For a 16×16 output tile, `tensor.matrix.f16_16x16.accumulate_at_f32` reads a 16×K window from one F16 view and a K×16 window from another. Pass each parent view with its row and column origin, its layout, and an incoming F32 fragment. Q27B scores 16 cache keys against 16 queries by reading the keys at the selected KV head and giving the query view transposed strides. For the value product, probabilities provide the transposed left operand and the value cache supplies the right. Both products keep the accumulator in registers. K can differ between the two calls. [Matrix tiles](matrix.loom)

When a softmax update returns one factor per query, `tensor.matrix.broadcast_rows_f32` gives every value channel in that query the same factor. Four subgroups can each supply four factors to form a 16×16 tile. The caller publishes the tile with its workgroup barrier and then loads it in the accumulator’s native fragment layout. Wider views take additional column stripes, including a partial final stripe. [Matrix tiles](matrix.loom)

For a dense 16×16×16 half-precision WMMA, `tensor.matrix.wmma16.wave32.layout` supplies the number of input elements per lane and the two strides mapping an accumulator register to its logical row. Bind `@tensor_matrix_rdna3` and `@tensor_matrix_rdna4` to the processor families in the composition. Both use 32 lanes and eight F32 results per lane. RDNA 3 alternates result rows between half-waves; RDNA 4 assigns eight consecutive rows to each half. A full fragment store handles this directly. The bounded BF16 store uses the same layout for partial tiles.

For example, paged attention loads a query in groups of 16 channels. A lane loads `operand_elements` channels starting at `(lane / 16) * (16 - operand_elements)` within the group. Lanes 16–31 read from channel 0 on RDNA 3 and channel 8 on RDNA 4. When a partial tile publishes only its live queries, `element * element_stride + (lane / 16) * half_stride` locates each result channel within its group. The same attention kernel can use both layouts. [Wave32 fragment layout](matrix_wmma.loom)

`attention.prefill.store_row_f32` publishes one lane’s channel packets for a live query. The caller gives it the physical output row, the first channel, the distance between packets and the stride between elements. For example, on RDNA 3, a half-wave starting at channel 1 writes 1, 3, …, 15 and then 17, 19, …, 31. All channels use the query’s reciprocal softmax mass. A gated model supplies its raw F32 gate logits. An ungated model can pass the output view for both bindings. A ragged tile calls the same routine only for rows it owns. [F32 attention output](attention_prefill_store.loom)

A projection can stage activations and output-major F16 weights in two shared panels. In this example each panel has 64 rows and a physical pitch of 72 half elements. Once the workgroup has published the panels, the weight reader supplies the right operand for a 16×16×16 tile at the requested K and output-column origins. The caller can reuse it across several activation tiles. [Transposed weight panels](matrix_transposed_rhs.loom)

```loom
%elements = template.apply<@tensor.matrix.f16_16x16x16.operand_elements>() : () -> (index)
%columns = index.constant 64 : index
%pitch = index.constant 72 : index
%lhs = vector.fragment.load<lhs> %activations[%row, %k] shape [%tile, %tile] : view<64x72xf16> -> vector<[%elements]xf16>
%rhs = template.apply<@tensor.matrix.f16_16x16x16.load_transposed_rhs>(%elements, %columns, %pitch, %weight_panel, %k, %column) : (index, index, index, buffer, index, index) -> (vector<[%elements]xf16>)
%sum = vector.mma %lhs, %rhs, %prior : vector<[%elements]xf16>, vector<[%elements]xf16>, vector<8xf32>
```

When two projections use the same activation, `tensor.matrix.f16_16x32.accumulate_pair_f32` reads each K16 activation fragment once. A wave accumulates 16 rows and 32 output columns from each weight panel. Its four F32 fragments carry the two products across successive panels. A dense SwiGLU caller publishes contiguous rows. A routed caller can gather rows for a selected expert into the same panel layout. Both own the input rounding, barriers, and activation applied to the completed products. [Paired projection](matrix_pair.loom)

A C++ kernel can use the same layout through `//motif/tensor:matrix_wmma_cxx`. For F16 or BF16 packets, each lane reads the K values its hardware consumes. The accumulator stays in registers for the next product. A fused output can use `wmma::row(first_row, lane / 16, element)` to locate the logical row of each result.

When an F32 softmax tile feeds a BF16 matrix product, one rounding can discard a small probability correction. `wmma::repack_lhs_pair(p)` and `wmma::repack_rhs_pair(p)` return the leading BF16 operand and its BF16 rounding correction in the requested matrix layout. Accumulate the leading product first, then the correction. Flash-Next uses the same split before writing the two terms into shared memory. Inkling uses the register operands directly. Each caller still chooses whether its accuracy contract calls for the second product.

```cpp
#include "motif/tensor/matrix_wmma.h"
namespace wmma = tensor::matrix::wave32;

auto lhs = wmma::load_operand(activation_row);
auto rhs = wmma::load_operand(weight_row);
sum = wmma::multiply(lhs, rhs, sum);
```

For row-major projections, `tensor.matrix.linear_half_f32` publishes one 64×128 tile with F32 accumulation and an optional F32 bias. A 256-thread workgroup shares each activation panel across 128 output channels and each weight panel across 64 rows. The caller selects F16 or BF16 and can supply either operand as packed half values or as F32 to round on load. Partial rows and final four-element K packets use the same executable. Qwen’s vision merger reads packed activations and weights. Inkling’s encoder projects F32 activations against BF16 weights.

When composing a projection directly from staged panels, pass the layout’s operand width to the activation reader, weight reader, and matrix product. On RDNA 4 each half-wave reads its own eight K values from shared memory. On RDNA 3 each lane reads all sixteen. Both paths accept the same staged weights.

Staged panels store the original 16-bit words. `tensor_matrix_panel_product` takes those words and the panel's precision. In C++, `wmma::multiply` takes typed packets and keeps their F16 or BF16 element type through the native matrix instruction. Inkling uses F16 for its image query/key and probability/value tiles, and BF16 for its text projections. A kernel that already holds the native per-lane fragments can pass them to `wmma::multiply_native`.

A contraction that returns a row-major bank of 16×16 F32 accumulators can pass the whole bank to `tensor.matrix.store_bf16_tile_wave32`. Supply the number of fragments per row and the first row and column in the output view. For example, a 32×64 wave tile supplies eight fragments, four per row. Each live element rounds once to BF16, including partial tiles at the matrix edges. A projection with a fused activation can still use `tensor.matrix.store_bf16_wave32` for each transformed fragment.

A projection that contracts weights by tokens holds its F32 results in `[channel, token]` order. `tensor.matrix.store_transposed_f32_strip` writes a bank of those fragments into a `[token, channel]` output. Four fragments cover 64 consecutive tokens and 16 channels. The provider is `//motif/tensor:matrix_transposed_store`. The caller passes its subgroup lane ID, the destination origin, and one 1 KiB workgroup-memory slice per subgroup. The store handles both matrix edges and synchronizes reuse of the slice between fragments.

`tensor.matrix.store_transposed_f32_strip_packets` also takes the number of consecutive channels to write per packet and whether to add to the destination. A wave32 projection can use eight channels per lane, and a wave64 projection can use four. Either choice covers a 16-by-16 fragment in one packet per lane. Residual projections read and update only the live destination elements. Subgroups can reuse the same scratch slice in different rounds when the caller orders the rounds with a workgroup barrier.

The gated-delta update retains a 128-key state column in four adjacent lanes.
It accepts normalized query/key fragments and explicit decay/update gates,
returning the updated fragment and column output. Callers retain the state
across their token loop and own loading, output scaling, and publication.

The [test package](test/) owns independent oracles and bounded workloads.
[Component authoring](../../docs/component-authoring.md) covers dependencies,
source/test separation, and the shared verification workflow.
