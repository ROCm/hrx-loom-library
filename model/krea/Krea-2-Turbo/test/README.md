# Krea model checks

Small authored workloads check request geometry, workspace admission, adapter
binding, and spatial tile ownership without learned parameters. Independent
integer and storage references exercise the same planners and copy commands
used by preparation and execution. Test overviews explain their oracles;
scenarios own shapes, boundary cases, and numerical acceptance.

Reusable numerical checks belong to [tensor motifs](../../../../motif/tensor/test/).
This package owns model composition and the learned regressions below. The
[development guide](../../../../docs/development.md#build-and-check) covers
ordinary execution, optional instrumentation, and benchmarks.

## Full model regression

`image_check.py` consumes a built card plus a `loom-fetch` installation
provided through `LOOM_MODEL_ASSETS`. Programs always come from the build;
checkpoint files stay in the external installation and are shared in place.
The test trusts those files to match the authored lock, which is a declared
Bazel input. No checkpoint is downloaded, prepared offline, or archived by the
test action.

The checker launches and joins a native server, requests real images, decodes
the RGBA8 PNG response, verifies opaque alpha, and compares whole RGB digests
from `reference.json`. The seeded requests cover 384×384 and
1024×1024 images at both 128- and 512-token text stages. The ordinary
and bounded-workspace INT8 presets share the same references.

The hashes catch changes in a fixed checkpoint, compiler, and device
configuration, including differences between source and archive, replay
after eviction, and variation across requests in a cohort. Checkpoint
identity and seed alone cannot guarantee identical pixels across
runtimes. A rounding change in a denoising step can change the final
composition. Before updating a reference, compare the previous and new
programs with the same compiler and weights, check the independent
tensor oracles, and inspect the generated images.

The decoder is test-only and uses the Python standard library. Independent
filtered rows test its five PNG predictors, checksum handling, geometry,
and rejection of unsupported formats. The installed model itself runs native
Loom programs and needs no Python model implementation or preparation script.

Lifecycle packages also check concurrent deterministic requests, changed seeds,
graceful and reset-peer disconnection, terminal outcome accounting, and a
subsequent clean replay. A disconnect can race successful completion; either terminal outcome
must retire the request exactly once. Protocol and model-level rejections are
checked separately, followed by another successful request.

The full tests are explicit `manual` targets. Their card, lock, providers,
server, checker, and configuration participate in cache identity. Editing
external weights without updating the lock intentionally does not invalidate
a cached result. The parent README gives provisioned execution commands.

## Original adapter regression

`adapter_check.py` loads the original softwatercolor checkpoint named in
`reference.json` through the real runtime preparation policy. Its four manual
targets cover source and bytecode providers with BF16 and INT8 base
checkpoints. Supply `LOOM_KREA_SOFTWATERCOLOR` as the absolute checkpoint path,
alongside `LOOM_MODEL_ASSETS` for the selected base installation.

The checker compares complete decoded images for one, two, three, four, and
seven selections; independent positive and negative strengths; a second name
for the same original file; and reverse-order replay. Signed-zero selections
must reproduce the base image. Unknown IDs fail even at zero strength, and
non-finite strengths fail at the HTTP input boundary.

Public drain/undrain operations hold concurrent requests until all clients
have arrived. Native execution counters establish that the requests actually
share cohorts, while per-image digests check differing selection counts and
reused scratch. An abortive client disconnect is followed by a deterministic
adapted replay and joined shutdown. Each ordered list has its own
reference because changing reduction order can change BF16 rounding.
The independent tensor error bounds apply to the arithmetic. They do
not define a perceptual threshold for a final image.

`adapter_binding_test.loom` separately executes the real source-selected callback
through the VM. Complete byte expectations check two cohort members with
different counts, repeated and nonmonotonic offsets beyond four GiB, unchanged
strengths and packet bytes, and an unmodified native offset table.

The adapter identity is test data rather than a model-card acquisition
dependency. Changing that identity in `reference.json` invalidates the test
cache. Its payload, like the base checkpoints, never enters Bazel.

The `_banks` and `_pressure` targets additionally use the original retroanime
file through `LOOM_KREA_RETROANIME`. They exercise two distinct banks with the
BF16 base in both provider representations. The bank check covers mixed
strengths, source order, repeated selections, cancellation, and replay. The
pressure check rejects an oversized union before the first successful capture,
alternates the two originals in space for one bank, rejects the union again,
and verifies that subsequent single-bank and base requests remain exact.

`vae_output_test.loom` exercises the production final convolution with sparse
filters selecting three distinct input channels. Known normalized samples cover
saturation, nearest-even ties, and values around quantization boundaries. Literal byte
oracles check packed channel order, opaque alpha, and guards without sharing
the device conversion arithmetic. The general convolution corpus owns tap and
reduction coverage; `vae_tiles_test.loom` checks packed-pixel crop ownership.
