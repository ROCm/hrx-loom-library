# Pocket model checks

The Loom tests use synthetic inputs to check individual decoder operations and
state transitions. Start with the streaming-state cases for continuity between
blocks, and the batch cases for what happens when requests change rows.
[Streaming state](streaming_state_test.loom) · [Batch state](batch_flow_state_test.loom) · [Test targets](BUILD.bazel)

## Full learned speech

The installed-service checker renders the same requests alone and under
batching. It also exercises voice reuse, cancellation, and playback across
text chunks. Run it against the source or bytecode package with a provisioned
checkpoint. The checker records the audio and logs for inspection.
[Requests and assertions](speech_check.py) · [Package setup and invocation](../README.md)
