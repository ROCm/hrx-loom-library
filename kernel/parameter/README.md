# Parameter preparation

`parameter.pack_f32_bf16` reads a contiguous range of F32 coefficients and writes the same number of BF16 coefficients in storage order. Pass the element count as both the workload and the first kernel argument, followed by disjoint source and destination buffers or views. An empty range launches zero workgroups. Conversion rounds to nearest with ties to even. [Kernel](bf16.loom) · [Numerical checks and benchmark](bf16_test.loom)

Fish uses this conversion when its checkpoint stores expert router weights as F32. Krea uses it to prepare incoming F32 adapter factors. Each model selects its checkpoint range and the lifetime of the resident result.
