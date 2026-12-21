# BF16 weight preparation

[`@parameter.prepare_bf16_panels`](bf16_panels.loom) selects a GPU packing
command and returns the destination size in bytes. An ordinary checkpoint
key returns zero so the caller can bind the original tensor.

* `panels/<name>` and `draft/0/<name>` transpose an 8 by 16 grid of
  256-element stripes in each 64 KiB panel. The permutation preserves
  every BF16 bit and the original byte length.
* `draft/<K>/<name>` with nonzero `K` quantizes draft projections in
  tiles of 16 rows. `K` is the row width and must be a multiple of 256
  up to 32,768. Each group of 32 coefficients becomes 32 signed bytes
  and one FP16 scale. The scales follow the codes. This changes the
  draft weights and can affect which proposals the target accepts.

The [projection test](../../model/Qwen/Qwen4-35B-A3B/test/projection_test.loom)
exercises the BF16 layout with its readers. The
[draft tile test](../text/qwen_sparse/test/draft_tiles_test.loom)
covers the quantized layout.
