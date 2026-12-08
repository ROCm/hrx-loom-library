# Speech service programs

A model links the `service` provider as a control input and implements two Loom template families. Each model package selects its implementations at link time.

* `speech.batch.pack` receives prepared model state and the scheduler’s selected requests. For each member, the model can read the offer bytes and find its resident row. It returns the payload to upload and a plan to keep until the last member completes. Both results can refer to the same buffer. See [batch.h](batch.h).
* `speech.forward` receives that plan and a borrowed execution context. The model calls `execution.dispatch(stage)` for each registered stage it needs and `execution.feedback(origin, length)` for the output bytes it will consume. The service orders those commands and makes the bytes available to the completion callback. See [execution.h](execution.h).

Request state, stage registration, and the interpretation of a completed row belong to the model. The native callback names and argument order live in [service.cxx](service.cxx).

An adapter that conditions one synthesis on several registered voices can use
`speech::Voices` in its request preparation callback. The view length is the number
of named entries in this request. `speech::voice(i, voices)` borrows the
model's published encoding at that position. Return `speech::PreparedRequest`
with the index of a reusable device checkpoint, or `-1` for a model that
conditions directly on its selected encodings. Models that take one voice can
keep a buffer parameter. See [request.h](request.h).

For a model with variable sequence state, the v4 cold entry receives the configured context limit and declares its maximum variable bytes per request. At synthesis, `speech::ContextRequest` requests the bytes for the actual prompt and its output allowance. In `speech.batch.pack_context`, each `ContextBatch` member supplies that length and its current origin in the stream binding. Pass them to the device with the member's work. A voice-checkpoint transfer uses the same range as the request that consumes it. See [batch.h](batch.h) and [request.h](request.h).
