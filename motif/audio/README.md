# Audio motifs

For encoder input, start with the helpers for mixing interleaved PCM to mono,
converting sample rates, and sizing the output. Filter choice and codec
padding belong to the caller. [Input PCM](pcm.loom) · [Reference samples](pcm_test.loom)

## Streaming PCM16

A decoder can pack each sample at its final store. The same motif checks the
live prefix when the service publishes a partial block. For playback at a
different speed, the shared playback program consumes those packed samples.
[Waveform producer and reader](waveform.loom) · [Encoding edge cases](waveform_test.loom) · [Streaming playback](../../program/audio/)
