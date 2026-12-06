# Audio kernels

The standalone F16 causal convolution compiles for a filter bank with fixed input channels, output channels, and input frame step. Set `audio.causal_convolution.inputs`, `audio.causal_convolution.outputs`, and `audio.causal_convolution.input_step` when compiling it. The defaults select a 64-channel input and output at the same frame rate. Input channels are a positive multiple of 32 and output channels a positive multiple of 16.

The default weight order is `[tap, input, output]`. With `audio.causal_convolution.packed_weights=true`, supply `[tap, input / 16, output, input % 16]`. Preparing that order once gives every invocation contiguous 16-coefficient reads from the same F16 bank.

Each launch supplies the current rows and frames, the tap count and dilation, a workgroup budget, the packed buffers, and an accumulation flag. When the flag is set, each output tile adds its previous F32 contents after applying the channel bias. Clearing it overwrites the destination. A row contains a positive multiple of 16 output frames. The same binary can process a different number of speakers or a different chunk length at each launch. The scalar F64 checks cover three input rates, multiple speakers, and a dilated filter. [Kernel](causal_convolution.loom) · [Numerical checks](causal_convolution_test.loom)

A model with multiple filter banks can pass each bank's dimensions directly to the panel template in its own launch adapter. Fish uses this form to schedule both encoding and synthesis from its live request table. [Audio motifs](../../motif/audio/README.md)
