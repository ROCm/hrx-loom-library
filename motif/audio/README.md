# Audio motifs

For encoder input, start with the helpers for mixing interleaved PCM to mono,
converting sample rates, and sizing the output. Filter choice and codec
padding belong to the caller. [Input PCM](pcm.loom) · [Reference samples](pcm_test.loom)

## Causal multi-channel convolution

The convolution templates apply a filter bank to a panel of input frames.
A streaming caller prepares the panel with the previous chunk's history and
can share it across output channels. The history helper updates a ring or
a chronological tail once all readers of the old samples have finished.
[Tiled convolution](causal_convolution.loom) · [Filter history](history.loom) · [Launchable kernel](../../kernel/audio/)

## Streaming PCM16

A decoder can pack each sample at its final store. The same motif checks the
live prefix when the service publishes a partial block. For playback at a
different speed, the shared playback program consumes those packed samples.
[Waveform producer and reader](waveform.loom) · [Encoding edge cases](waveform_test.loom) · [Streaming playback](../../program/audio/)
