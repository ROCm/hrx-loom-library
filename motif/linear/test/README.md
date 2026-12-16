# Linear motif tests

`ggml_dot_test.loom` checks signed 32-code integer dots at the I8 limits
and uses cancellation to exercise the F32 rounding order of the planar
Q4_K/Q5_K contraction. Both run on AMDGPU and Vulkan.

`lora_test.cxx` exercises the shared rank-one update with 517 input and 259
output columns. Both widths end in a partial stripe of the workgroup. One
workgroup processes two live rows, and a third row retains its sentinel. The
same scenario runs against the AMDGPU and Vulkan execution profiles.

`qk_f16_full_tile_test.loom` projects two packed weight records into a rectangle
inside a larger output. Row-dependent activations and column-dependent scales
distinguish row and column order. Q5_K and Q6_K each run at two workgroup
widths on AMDGPU and Vulkan, with a scalar reference and guards on both sides.
