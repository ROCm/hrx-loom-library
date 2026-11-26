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
