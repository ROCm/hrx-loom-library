# Target bindings

A motif can declare a target and use it to specialize a template. The caller supplies the concrete identity. Kernels, programs, and numerical tests that compose the same motifs can share these definitions by depending on the same library. The linker then sees each definition once, including when independent dependencies both bring it in.

`//target:matrix` supplies `@tensor_matrix_rdna3` and `@tensor_matrix_rdna4` for the tensor matrix templates. They bind the gfx11 and gfx12 families. Kernel launches specify subgroup size where required. A composition that supplies these symbols itself can use the underlying motifs directly.

A `loom_target_bindings` library contains only named hardware families. The checked-in Loom source travels with source-form packages and the same library compiles to a single relocatable module for archive packages. HRX target and execution profiles still specify which artifacts to build and which hardware to exercise.
