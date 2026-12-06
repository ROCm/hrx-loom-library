# Parameter preparation

`parameter.pack_f32_bf16` reads a contiguous range of F32 coefficients and writes the same number of BF16 coefficients in storage order. Pass the element count as both the workload and the first kernel argument, followed by disjoint source and destination buffers or views. An empty range launches zero workgroups. Conversion rounds to nearest with ties to even. [Kernel](bf16.loom) · [Numerical checks and benchmark](bf16_test.loom)

Krea supplies the length of each F32 adapter factor as a kernel argument. Fish stages an element count alongside each checkpoint range and calls `parameter.pack_f32_bf16_span` from a single recorded grid for router matrices, normalization gains, and recurrent coefficients. The template takes the element count, the source view, and the destination buffer. It distributes the complete span over the calling kernel's one-dimensional grid. Each model owns the lifetime of its resident result.
