# Linear programs

The `ggml_bf16` provider selects arithmetic for projections of BF16 activations
against GGML integer codes. RDNA uses native grouped dots. Vulkan 1.3 widens
the operands to F32, then sums each adjacent pair. Both apply the stored GGML
block scale after the contraction. Inkling and Flash-Next link the same
[arithmetic selection](ggml_bf16.loom).

`ggml_project_q6k_q8_1_x4_rows` projects an activation matrix with `M`
rows and `K` input features onto `N` output channels. Command preparation
supplies `M`, the number of 256-feature blocks per weight row, `N`, and a
workgroup budget from 0 to 10,000. Each binding can start at the matrix
origin in a larger allocation.

```loom
command.launch @ggml_project_q6k_q8_1_x4_rows[%rows, %blocks, %outputs, %budget](%activations, %weight, %scores) : [index, index, index, index](view<[%rows]x[%blocks]x2x144xi8>, view<[%outputs]x[%blocks]x210xi8>, view<[%rows]x[%outputs]xf32>)
```

Each Q8_1 x4 activation row occupies `K / 128 * 144` bytes. Each Q6_K
weight row occupies `K / 256 * 210` bytes. The output contains `M × N`
row-major F32 scores. K is a multiple of 256 between 256 and 32,768, and N
ranges from 1 to 262,144. The three bindings must be disjoint.

A cohort holds up to 32 activation rows in the accumulator bank. Seven rows
share one pass over the weights. Thirty-three rows use a full cohort and a
one-row tail. Zero rows or a zero workgroup budget leave the output untouched.
The same [contraction](../../motif/linear/ggml/q6_k_q8_1_x4_panels.loom)
implements the [fixed-row kernel exports](../../kernel/ggml/linear/).

### Scaled F16 prompt projections

Use `ggml_project_scaled_f16_store` to project a matrix of prompt activations
through one GGUF weight bank. Use `ggml_project_scaled_f16_swiglu` for two
weight banks and a fused `SiLU(gate) * up` result. Both read the same scaled
F16 input and write row-major F32 output. A model selects the GGUF type,
weight rounding policy, and tile size during preparation and binds the
weights at dispatch. Link the weight reader for Q4_K, Q5_K, Q6_K, or Q8_0.

```loom
command.launch @ggml_project_scaled_f16_store[%tile_rows, %format, %contract_weights, %inputs, %outputs, %rows](%input, %scales, %weight, %output) : [index, index, i1, index, index, index](buffer, buffer, buffer, buffer)
```

The plain command visits output tiles along workgroup X. Its
`ggml_project_scaled_f16_store_rows_first` counterpart takes the same
arguments and visits row tiles along X. Neighboring groups can reuse a
weight panel across prompt rows in that order. The matrix format, row
extent, and stored values are identical.

When a device producer determines the row count, the enclosing command loads
it after the producer completes. Each projection can reuse that SSA value to
size its grid. The kernel also receives the view that describes its input
extent. Both counts may come from the same word. A zero grid leaves the
output untouched. The indirect grid keeps a physical group for each scheduled
row tile and shares the target's worker budget across output channels. It
budgets 16 groups per reported execution unit, or 256 groups when the count
is unavailable. Each group visits its remaining channel panels at grid stride
and reuses its activation, weight, and scale storage between panels.

```loom
%panel_rows = view.load %grid_rows[0] : view<1xi32> -> i32
command.launch @ggml_project_scaled_f16_store_indirect[%tile_rows, %format, %contract_weights, %inputs, %outputs, %panel_rows](%live_rows, %input, %scales, %weight, %output) : [index, index, i1, index, index, i32](view<1xi32>, buffer, buffer, buffer, buffer)
```

The row tiles cover 64, 128, or 256 rows. For a prompt padded to a multiple
of 64, `ggml_scaled_f16_fit_tile_rows(padded_rows, limit)` returns the largest
tile that divides the extent and fits the caller's limit (64, 128, or 256).
For example, 192 rows use three 64-row tiles. With a limit of 256, 384 rows
use three 128-row tiles. An empty prompt returns the requested tile and
launches zero row groups. The same choice works for indirect dispatch when
both device counts are padded to a multiple of the selected tile.

A producer with spare row storage can call
`ggml_scaled_f16_panel_extent(padded_rows, capacity)` before packing. Both
arguments are row counts aligned to 64. For example, 432 tokens need at
least 448 physical rows. With 512 rows of storage, the packer can zero the
tail through row 511 and run two 256-row projections. A 448-row allocation
uses seven 64-row tiles. The packer still takes 432 as its live count.

When the scheduled extent comes from the device,
`ggml_scaled_f16_panel_counts(scheduled, outputs, wide_columns)` routes it
to one of three indirect launches in 64-, 128-, and 256-row order. An
inactive launch receives zero. For example, at 384 rows and 192 output
channels the plain store takes the 64-row path because its wider tiles
write 128 channels. A fused gate at the same dimensions takes the 128-row
path because its wider tiles write 64 channels.

The maximum row extent is 8,192. Each plain tile covers 64 output channels for
the 64-row schedule and 128 channels for the wider schedules. A fused tile
covers 64 channels at every size. The output width must be a multiple of
that channel count. The input width must be a multiple of 64 for Q8_0 or
256 for the K-quant formats.

### Dense floating-point projections

Use `linear_panel_grid(rows, outputs, units)` in the launch configuration and
`@linear.panel.project` in the kernel body. Activations have shape
`[rows, inputs]`, weights have shape `[outputs, inputs]`, and an optional
F32 bias has one entry per output channel. Both matrices are row-major. The
input width must be a multiple of four and the output width a multiple of 128.

One workgroup projects 64 rows onto 128 channels at a time. Groups reuse their
weights across input rows and stride to further row tiles as the input grows.
F32 or packed activations and weights feed F16 or BF16 products with F32
accumulation and output. The caller selects the arithmetic independently of
weight storage, so Inkling can read packed filters and Muse can read its
original F32 patch filter through the same [projection](panel.loom).
