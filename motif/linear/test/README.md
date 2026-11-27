# Linear motif tests

`lora_test.cxx` exercises the shared rank-one update with 517 input and 259
output columns. Both widths end in a partial stripe of the workgroup. One
workgroup processes two live rows, and a third row retains its sentinel. The
same scenario runs against the AMDGPU and Vulkan execution profiles.
