# Text-service programs

Text programs own source-defined policy consumed through Loom's text service:
chat formatting, request options, streaming output interpretation, and queued
execution. Public exports follow the versioned `text_*_vN` ABI. Transport and
request scheduling remain in the service runtime.

Qwen and Inkling frame a request in their own chat formats, then call
`text.input.prepare` with the rendered UTF-8, image markers, and available
token capacity. The family supplies the byte lengths it prepended and consumed.
Qwen can add a user role prefix. Inkling consumes the spelling of a stop token
already held by the decoder. The provider locates each image in the resulting
token stream and checks its placeholder IDs before returning its span.

An exact fit returns all IDs. An overflowing request returns the first count
that exceeds capacity and an empty ID buffer. The service can request the
full count without retaining the IDs. Count-only requests with images also
validate their spans against the complete token stream. [Input provider](input.loom)

For a projector that accepts one packed input and writes a contiguous F32
output, the image provider implements device submission and batch completion.
The family selects compatible requests, picks its stage, and calls
`text.image.dense_rows` with the number of requests, rows per request, and
columns per row. The resulting plan maps each device row back to its input.
The two Qwen models use their checkpoint feature widths. Inkling packs one image per finite job and returns 2,304 columns per row. Its request forecast uses `text.image.request_rows` to count retained rows across all images in a message. [Image provider](image.loom)

The [sampling provider](sampling.loom) implements `text_request_defaults_v2`
and `text_request_options_v2`. A text model can list `//program/text:sampling`
in its primary inputs to use deployment defaults, per-request overrides, and
the request nonce for an implicit seed. Its `text_bind_request_v2` copies
the resulting 24-byte policy into the model's resident row. The sampler
and chat programs share [JSON string decoding](request_strings.loom), so
escaped option keys and ordinary UTF-8 keys have the same meaning.

A chat template that includes a probability or effort in its prompt can call `text.format_fraction` with a validated value in [0, 1]. Equivalent request numbers such as `0.4200` and `4.2e-1` produce the same tokenizable text, `0.42`. The formatter returns the shortest decimal that rounds to the input binary64 value, using scientific notation below `0.0001`. [Request numbers](request_number.cxx)

The [resident origins provider](resident_origins.loom) applies the service's
ownership events to a five-word row containing read, write, KV, fork-position,
and page-map fields. The service can change a few residents in any order when
forking or resuming conversations. Each event updates the two recurrent byte
origins and the fork position. Qwen and Inkling use this layout.

[`publication.h`](publication.h) is the C++ source interface to completed-epoch
publication. Its nested records group borrowed inputs, completed results, and
caller-owned outputs while flattening to the native fourteen-argument v1 ABI.
The `:publication` provider exports the header without a bytecode module.
Model-specific feedback layouts remain with their producers; this interface
carries them as opaque borrowed buffers.

[`qwen3_8/`](qwen3_8/) implements the shared dense/Flash Qwen policy, including
ordinary and media epochs, speculative acceptance, and retained history.
