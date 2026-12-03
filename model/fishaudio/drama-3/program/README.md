# Drama 3 waveform decoder

An acoustic frame contains ten codes and expands into 2,048 mono samples at 44.1 kHz. The semantic book has 4,096 eight-dimensional embeddings. Each of the nine residual books has 1,024. The sampler's larger residual vocabulary is preserved when a take is used as dialogue history. The DAC saturates each lookup to the last entry of that book. Each book has its own learned projection to 1,024 channels. The decoder sums the ten projections, including their biases.

Eight causal transformer layers refine that signal. Each uses sixteen heads of width 64, interleaved rotary pairs, and a window of 128 acoustic frames. Two stride-two convolutional stages precede four waveform upsampling stages with strides 8, 8, 4, and 2. Each waveform stage applies three Snake residual units with dilations 1, 3, and 9. The last convolution and tanh produce mono floating-point PCM.

## Batching independent streams

Activations have shape `[packed row, time, channel]`. A membership entry contains the resident row and its absolute starting acoustic frame. For example, a chunk with `[(4, 128), (1, 0)]` continues the stream in slot four and starts a new stream in slot one. Rows may be packed in a different order for every chunk. Completed slots can immediately start new streams at frame zero.

The convolutions keep only the input tail required by their receptive field. Attention retains the preceding 127 keys and values at each layer. Each read uses the request's absolute time to distinguish prior chunks, this chunk, and the zero-padded beginning of the utterance. History publication follows the corresponding reads. Several time workgroups may still need the old tail while a chunk is executing. Position zero makes old data in a reused row unreachable.

Convolution weights have shape `[tap, input, output]` and are shared by the entire batch. The depthwise layout is `[tap, channel]`. Activations, reductions, and state use F32, with dense filter coefficients in F16. All nine kernels accept runtime launch extents. The numerical kernel package can also be used independently of the text sampler to decode saved acoustic codes.

## Reusing an accepted take

A take pairs the directed line and its speaker with the sampled code grid. The portable audio payload stores twenty bytes per acoustic frame, about 431 bytes per second. `fish.take.capture` writes a chunk into a caller-supplied view. `fish.take.inspect` checks external payload geometry and vocabulary before admission. `fish.take.replay` writes prompt rows directly into their destination after that line's text. For example, a frame beginning with semantic code 17 has prompt token `semantic_begin + 17`, followed by all ten original codes. The same accepted take can condition several subsequent performances without decoding or re-encoding audio.

A Fish client stores the complete `FISHD3T1` artifact. It starts with that eight-byte ASCII tag and a little-endian unsigned 64-bit acoustic byte count. The frame-major grid follows at byte 16, followed immediately by the original UTF-8 directed line. Speaker tags refer to the positions in the ordered speaker references. Expression cues, punctuation, whitespace, and the sampled codes all survive a restart. Reopen with the same cast order and a compatible Drama 3 checkpoint.

`fish.take.pack` constructs that envelope at completion. `fish.take.open` checks the identity, record bounds, code grid, and directed text once at admission and returns the absolute text offset and number of acoustic frames. It accepts a bounded record inside a packed history, including an unaligned start. The prompt builder can use views of the original buffer throughout a request.
