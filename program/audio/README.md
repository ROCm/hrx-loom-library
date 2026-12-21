# Streaming audio playback

Decoders that emit mono PCM16 can share pitch-preserving playback. Each
stream supplies its own rate and history. At native speed the decoder can
publish its [packed waveform](../../motif/audio/waveform.loom) directly.

The planner uses the sample clock to size the next output block. The device
matches and crossfades waveform segments, carrying their overlap across
calls. A final call can drain retained samples even with empty input.
[Sample clock and packet layout](playback.h) · [Host planner](playback_plan.cxx) · [Device implementation](playback.cxx) · [Streaming checks](playback_test.loom)
