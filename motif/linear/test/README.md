# Linear motif tests

`ggml_dot_test.loom` checks signed 32-code integer dots at the I8 limits
and uses cancellation to exercise the F32 rounding order of the planar
Q4_K/Q5_K contraction. Both run on AMDGPU and Vulkan.

`lora_test.cxx` exercises the shared rank-one update with 517 input and 259
output columns. Both widths end in a partial stripe of the workgroup. One
workgroup processes two live rows, and a third row retains its sentinel. The
same scenario runs against the AMDGPU and Vulkan execution profiles.
