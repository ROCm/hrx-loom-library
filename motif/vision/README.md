# Vision algorithms

Vision motifs own reusable image-encoder arithmetic and storage contracts.
Their callers supply geometry, precision, and buffers. Model composition owns
checkpoint names, launches, and output lifetimes.

Qwen and Inkling read decoded pixels in display coordinates. The shared
pixel routines resolve the EXIF orientation to an origin and two signed strides
outside the pixel loop. Each caller reads the original pixel storage and supplies its
trained alpha background, white for Qwen and an 8-pixel checkerboard for Inkling.
The same address calculation covers RGB and RGBA. [Pixel routines](pixels.loom)

Qwen and Inkling group four spatial patches into each output cell. For an image
six patches wide, the first cell takes raster positions 0, 1, 6, and 7.
Qwen uses those coordinates for pixel reads, learned positions, and rotary
attention. Inkling keeps raster order through attention, skips its class row,
and gathers the four patches when it projects into the decoder.
[Spatial patch order](patch_grid.loom)

The [Qwen3.8 family](qwen3_8/README.md) shares its 1152-wide feed-forward
schedule between original F16 and BF16 matrix representations, with F32
accumulation and residuals.
