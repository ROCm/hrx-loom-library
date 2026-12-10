# Vision algorithms

Vision motifs own reusable image-encoder arithmetic and storage contracts.
Their callers supply geometry, precision, and buffers. Model composition owns
checkpoint names, launches, and output lifetimes.

Qwen, Inkling, and Muse read decoded pixels in display coordinates. The shared
pixel routines resolve the EXIF orientation to an origin and two signed strides
outside the pixel loop. Each caller reads the original pixel storage and supplies its
trained alpha background, white for Qwen and Muse and an 8-pixel checkerboard for Inkling.
The same address calculation covers RGB and RGBA. [Pixel routines](pixels.loom)

Qwen and Muse use the same tiled, separable device filter. The host prepares
one coefficient table per axis and uploads the original pixels once. Qwen
selects bicubic F32 coefficients and writes interleaved RGB8. Muse selects
signed 22-fractional-bit Lanczos coefficients, rounds to a byte after each
axis, and writes normalized F16 directly into channel-major patches. A
workgroup keeps eight horizontal rows in shared memory for the vertical
pass. [Device filter](resize.loom), [packet layout](../../program/text/image_pixels.loom)

Inkling and Muse interpolate learned position tables at patch centers. The table
stores consecutive channels for each spatial position. Inkling samples columns
along the inner axis, extends the border values, and reserves a separate class
token. Muse uses patch rows as the inner extent before flattening and assigns
zero to samples outside its trained grid. When an image has more patches than
the trained grid, the first and last patch centers receive less than the full
weight of the border entries. [Position sampling](position_grid.h)

Qwen and Inkling group four spatial patches into each output cell. For an image
six patches wide, the first cell takes raster positions 0, 1, 6, and 7.
Qwen uses those coordinates for pixel reads, learned positions, and rotary
attention. Inkling keeps raster order through attention, skips its class row,
and gathers the four patches when it projects into the decoder.
[Spatial patch order](patch_grid.loom)

In the Qwen and Inkling image encoders, a 16 × 16 attention tile has query
rows and key columns. Each lane owns one key column for eight query rows.
Lanes 0–15 cover all sixteen keys for one set of rows, and lanes 16–31 cover
them for the other set. A maximum or sum across sixteen lanes gives each
query row its own softmax. In Loom, use
`kernel.subgroup.reduce<maxnumf> %scores {cluster_size = 16}`. In C++, the
same operation is `loom::kernel::subgroup::reduce::maxnumf<16>(scores)`.
The [matrix layout](../tensor/README.md) determines which rows each half owns.

The orientation matters when reusing an attention tile. With keys as rows and
queries as columns, a lane can reduce its eight key values locally and combine
the result with the lane sixteen positions away. The shared `repack_rhs`
helper puts those probabilities in the key order needed by the next matrix
product. [Wave32 matrix operands](../tensor/matrix_wmma.h)

The [Qwen3.8 family](qwen3_8/README.md) shares its 1152-wide feed-forward
schedule between original F16 and BF16 matrix representations, with F32
accumulation and residuals.

Inkling's 64-channel heads and Muse's 96-channel heads use the same
[bidirectional attention tile](matrix_attention.h). The caller packs Q and K
by patch rows and V by channel, then supplies a consecutive key range per
query tile. A global layer passes the full image. A windowed layer places
patches in window order and passes only the selected window. Both use F32
online softmax and store only the final output for each live patch.

Inkling and Muse also share the F32 layer normalization and erf-based GELU used between projections. Each workgroup normalizes a row using the caller's trained gain, bias, and epsilon. The caller supplies row addresses, which lets Muse change between raster and window order while it normalizes. [Row activations](activations.h)
