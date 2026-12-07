# Audio

`pcm.loom` owns the input geometry shared by speech encoders. A decoded
recording supplies a buffer of complete interleaved F32 frames, its positive
sample rate in Hz, and its positive channel count.

| Function | Result |
| --- | --- |
| `audio.mono(samples, channels)` | One F32 sample per frame, averaged in channel order. A mono source retains its original buffer. |
| `audio.rate_ratio(source_hz, destination_hz)` | The reduced pair of positive integers `(up, down)` giving output frames per input frame. |
| `audio.resampled_frames(frames, up, down)` | The number of output positions strictly inside the input duration, rounded up for a partial last interval. Zero input frames gives zero output frames. |

For example, a 48 kHz input uses `147/160` at 44.1 kHz and `1/2` at
24 kHz. This geometry applies both when sizing storage at upload and when
placing samples into it. Filter coefficients, accumulation precision, and
codec padding belong to the consumer. Pocket TTS uses a Kaiser low-pass
filter, trims at a pause, and pads to 1,920 samples. Fish DAC uses a Hann
low-pass filter and pads to 2,048 samples.

`audio.resample.sinc_hann` converts finite mono PCM at rational clocks with explicit rolloff and filter width. It computes each visited phase once, retains one row of F32 coefficients, accumulates in F64, and zero-extends both ends. Equal rates reuse the input buffer.

## Causal multi-channel convolution

`audio.causal_convolution.f16_tile` computes 16 consecutive frames by 16 output channels. The caller supplies an F16 input panel `[row, (frames - 1) * input_step + (taps - 1) * dilation + 1, inputs]`, with the causal prefix followed by the new frames. With `input_step=1` each output advances one source frame. Strided encoders advance by the downsampling factor using the same matrix tile. A single `[taps, inputs, outputs]` F16 filter bank serves every row. Input width is a positive multiple of 32. The tile accumulates in F32 across all input channels and taps. A nonzero bias width adds one F32 bias per channel at the final store. For phase-packed output, the bias repeats every bias-width channels. The width divides the output width and is a multiple of 16. Zero selects the unbiased filter. A streaming decoder can gather the short input history once per chunk and reuse it across all output channels.

The strided panel and tile templates take an `accumulate` value. When set, the tile owner reads its original F32 destination and adds it after the bias, so a residual connection can update the signal in place. When clear, the tile overwrites its destination.

A prepared bank can store 16 adjacent input coefficients per output in the physical order `[tap, input / 16, output, input % 16]`. A lane that owns one output can then read a whole coefficient vector at once. Pass `encoding.layout.strided [1, 16]` to `audio.causal_convolution.f16_tile_strided` or `f16_panels_strided`. This layout describes a logical `[16, outputs]` slab. Consecutive slabs are contiguous in increasing input order, then tap order. Dense and prepared banks have the same byte length.

`audio.causal_convolution.grid` divides the workgroup budget over output channels, time tiles, and streams. Each subgroup in `audio.causal_convolution.f16_panels` strides along those three axes using 64 threads per group. The filter supplies its channel widths and input frame step at specialization. Both cohort size and chunk length can vary between launches. For a two-tap polyphase upsampler the output columns can encode all phases side by side. The caller supplies the phase-packed coefficients and interprets those adjacent columns at the higher sample rate.

`history.loom` publishes the newest samples for a causal filter. A codec
with time-major rows supplies its channel width, absolute frame position,
and resident ring. A channel-major filter supplies its padded channel as a
one-lane window and publishes the chronological tail. Each worker owns
distinct destinations. A partial ring update preserves earlier samples for
the next block. The caller orders publication after all readers of the old
history and controls its own startup padding.

## Streaming PCM16

A waveform producer can publish PCM16 from its final sample calculation. Each row starts with little-endian signed samples and ends with one validity word per 64 samples. The model uses `audio.pcm16.row_bytes` to size the row. The CPU checks the published prefix before passing the sample span to the consumer. The validity words keep nonfinite synthesis results observable while allowing every PCM16 code, including both clipping rails.

Assign each tile to a one-dimensional workgroup. Each worker calls `audio.pcm16.store` for its samples and keeps the largest returned status, starting at zero. All workers call `audio.pcm16.finish_tile` together. It takes the unsigned workgroup maximum and publishes the earliest invalid position. A single CPU worker can visit all 64 samples and write its status directly. GPU workers can divide those samples across a workgroup. A decoder that reuses shared input storage for the next tile orders that reuse itself.

`audio.pcm16.feedback(row, origin, capacity, live, playback)` returns the byte offset of the first sample and whether the block can be published. The decoder passes the offset immediately after its own metadata. For example, Pocket puts a four-byte EOS score first. Its native samples begin at byte 4, and its processed samples begin at byte 8 because playback inserts a four-byte status. A native terminal block may publish an empty prefix. A processed packet always carries status, even when its output is empty.
