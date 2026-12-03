# Audio kernels

The causal F16 convolution evaluates groups of 16 frames and 16 output channels with F32 accumulation. The caller supplies the filter geometry, input frame step, and a workgroup budget. Each subgroup walks its assigned panels across the live rows. A scalar F64 oracle covers different input steps and a dilated multi-tap filter. [Kernel](causal_convolution.loom) · [Numerical checks](causal_convolution_test.loom)
