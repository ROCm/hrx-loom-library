# Pocket model checks

The streaming-state tests dispatch a single live request through the same kernels
that serve a full batch. The pointwise and projection scenarios compare entire
padded row banks with scalar references as the active count changes. The
attention checks compare resident cache contents with separately sliced
single-request tensors after each membership change.
[Streaming state](streaming_state_test.loom) · [Pointwise](batch_pointwise_test.loom) · [Projection](batch_projection_test.loom) · [Attention](batch_attention_test.loom)

## Full learned speech

The installed-service checker renders the same requests alone and under
batching. It also exercises voice reuse, cancellation, and playback across
text chunks. Run it against the source or bytecode package with a provisioned
checkpoint. The checker records the audio and logs for inspection.
[Requests and assertions](speech_check.py) · [Package setup and invocation](../README.md)
