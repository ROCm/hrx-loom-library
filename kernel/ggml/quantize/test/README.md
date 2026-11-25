# Q8 activation quantization checks

The [planar checks](q8_1_planar_test.loom) pack zero, one, or two rows of
65 blocks. The last workgroup has a single active lane. The same scenario
also covers 1 × 896, 17 × 4,096, and 128 × 8,192 activations. An independent
reference checks the signed codes and both metadata words at the end of the
live rows. It compares the complete input and output allocations, including
guard bytes and storage beyond the last live row.

The [x4 checks](q8_1_test.loom) preserve the packed Q8_1 x4 format through the production
[kernel](../q8_1_x4_f32.loom). The scalar IR reference uses logical block order
and integer rounding independently of the GPU's lane layout and conversion
instructions. Complete storage comparisons include input preservation and
guards around caller-owned payloads.

The [component authoring guide](../../../../docs/component-authoring.md)
describes the shared test and benchmark workflow.
