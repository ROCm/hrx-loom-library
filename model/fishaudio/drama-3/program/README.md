# Drama 3 speech programs

An acoustic frame contains ten codes and expands into 2,048 mono samples at 44.1 kHz. The semantic book has 4,096 eight-dimensional embeddings. Each of the nine residual books has 1,024. The sampler's larger residual vocabulary is preserved when a take is used as dialogue history. The DAC saturates each lookup to the last entry of that book. Each book has its own learned projection to 1,024 channels. The decoder sums the ten projections, including their biases.

Eight causal transformer layers refine that signal. Each uses sixteen heads of width 64, interleaved rotary pairs, and a window of 128 acoustic frames. Two stride-two convolutional stages precede four waveform upsampling stages with strides 8, 8, 4, and 2. Each waveform stage applies three Snake residual units with dilations 1, 3, and 9. The last convolution and tanh produce mono floating-point PCM.

The semantic output head loads the end token and the 4,096 acoustic rows directly from the original BF16 checkpoint tensor. They occupy consecutive score columns in that order. The separate input embedding serves the full text vocabulary.

## Batching independent streams

Activations have shape `[packed row, time, channel]`. A membership entry contains the resident row and its absolute starting acoustic frame. For example, a chunk with `[(3, 128), (0, 0)]` continues the stream in slot three and starts a new stream in slot zero. Rows may be packed in a different order for every chunk. Completed slots can immediately start new streams at frame zero.

Each command reads the packed row count at entry. The recurrent scan also needs the number of requests. Two requests contributing prompt fragments of 24 tokens and one token give 25 packed rows and two spans. Kernels receive those counts as launch workload values. This lets Loom prepare the grids together while numerical kernels still receive the views they need for membership, positions, and state.

Prompt prefill packs up to 384 rows across the admitted requests. Longer prompts resume from their previous position. The budget bounds one shared workspace and lets each dense projection reuse its weights across a typical voice reference in one dispatch. Channel-wise kernels divide work among the live rows and stride over channels. Each recurrent filter publishes only the last three rows of its stream.

Dense Q8 and F16 projections use the same tiled matrix contraction as the text models. On RDNA a workgroup shares its weight panel across 64 Q8 or 128 F16 input rows. On Vulkan each subgroup accumulates one 16-by-16 output fragment. The dense F16 path stages 64 contraction elements at a time and accumulates in F32. The last tile masks unused rows. Prompt attention uses the text attention motif across up to 16 causal queries at a time. Every tile starts in a single stream. Packing a shorter or longer neighboring line leaves its attention reductions in the same order. Frame prediction uses one decode query per resident slot. The recurrent scan still advances each stream in order, and each packet carries one extra acoustic label for the last row’s prediction target. Generation carries one row per live stream. Reference encoding and waveform decoding need only the fixed membership prefix.

The first predicted frame goes straight to the waveform decoder. For continuing speech, the host queues up to two predictions when the batch has open lanes and up to four when it is full. Each request stops at its own waveform boundary, context limit, or end marker. Its neighbors can finish their own blocks in the same batch. The device records ten codes per accepted frame in original request order and feeds the surviving rows into the next prediction. The host reads the group once and publishes each request’s actual PCM length. A newly admitted performance brings the whole group down to one step for first audio.

The service backs each resident slot independently. The command passes a stride spanning that slot’s attention, recurrence, sampler, and waveform state. Compact input and output tensors use the packed row. A late arrival can therefore use slot three while slots one and two have no backing.

The waveform transformer and the single-tap ConvNeXt projections use the same F16 panel as the acoustic predictor. Each packed request supplies one row per frame. A subgroup reads contiguous F16 coefficients and reuses them across those rows, and the biased entry adds the channel bias as it writes the result. The resident bank keeps these matrices in checkpoint order.

The temporal convolutions keep only the input tail required by their receptive field. Attention retains the preceding 127 keys and values at each layer. Each read uses the request's absolute time to distinguish prior chunks, this chunk, and the zero-padded beginning of the utterance. History publication follows the corresponding reads. Several time workgroups may still need the old tail while a chunk is executing. Position zero makes old data in a reused row unreachable.

Temporal convolution weights have shape `[tap, input, output]` and are shared by the entire batch. The depthwise layout is `[tap, channel]`. Activations, reductions, and state use F32, with dense filter coefficients in F16. Launch grids follow the live cohort and the number of frames. The numerical kernel package can also be used independently of the text sampler to decode saved acoustic codes.

## Registered voices

Registration retains the tokenized reference, its transcript, and the acoustic codes. The first performance can populate a numerical checkpoint for the complete 16-row attention tiles that fit in one prompt submission. The acoustic predictor consumes the next label, so the last reference row stays available to join a different second request, prior turn, or line. Attention starts a tile at each request's span in a packed batch. The sum for one request then uses the same reduction order when another joins.

Each saved row contributes 2,048 KV bytes in each of 23 attention layers. The 30 recurrent layers also retain 65,863,680 bytes of matrices and convolution history. A transfer carries the checkpoint's byte offset, the number of populated rows, the direction, and the resident performance row. One command can save one voice while restoring another through the same binding. Speech ABI 3 gives each active checkpoint its exact byte range in the shared conditioning buffer. A warm line restores the prefix and computes the remaining rows. A cold line rebuilds the same prefix from the registered speaker. Both then start the sampler and waveform decoder. Voice removal honors requests already admitted by the speech service. The portable take contains the codes and transcript needed to reproduce the prompt on a fresh server.

## Reusing an accepted take

A take pairs the directed line and its speaker with the sampled code grid. The portable audio payload stores twenty bytes per acoustic frame, about 431 bytes per second. `fish.take.capture` writes a chunk into a caller-supplied view. `fish.take.inspect` checks external payload geometry and vocabulary before admission. `fish.take.replay` writes prompt rows directly into their destination after that line's text. For example, a frame beginning with semantic code 17 has prompt token `semantic_begin + 17`, followed by all ten original codes. The same accepted take can condition several subsequent performances without decoding or re-encoding audio.

A Fish client stores the complete `FISHD3T1` artifact. It starts with that eight-byte ASCII tag and a little-endian unsigned 64-bit acoustic byte count. The frame-major grid follows at byte 16, followed immediately by the original UTF-8 directed line. Speaker tags refer to the positions in the ordered speaker references. Expression cues, punctuation, whitespace, and the sampled codes all survive a restart. Reopen with the same cast order and a compatible Drama 3 checkpoint.

`fish.take.pack` constructs that envelope at completion. `fish.take.open` checks the identity, record bounds, code grid, and directed text once at admission and returns the absolute text offset and number of acoustic frames. It accepts a bounded record inside a packed history, including an unaligned start. The prompt builder can use views of the original buffer throughout a request.

## Drawing acoustic codes

One 256-thread workgroup samples a row of logits for one live stream. The semantic head can select EOS or any of 4,096 codes. Each of the following nine heads selects a residual code, where zero is a valid sound code. `fish.sample.codebook` uses the same executable for every book.

Fish applies the rank limit and probability limit independently. For example, given eight equally likely sounds, a top-k of four and a top-p of one half admit the first four. The cumulative probability includes the candidate itself. A candidate exactly at the limit is eligible, and the most likely candidate is always eligible. A semantic draw that repeats any of the preceding sixteen sounds gets an independent draw with temperature 1, top-k 30, and top-p 0.95.

Scores and predicted labels are in packed-row order. The sampler writes the token ID and semantic code into the first two words of each label. Each residual draw fills its own word before the next layer reads it. Each membership entry selects a stable request slot. Its controls hold F32 temperature and top-p bits followed by I32 top-k. Its state supplies the I64 seed and completed frame count. The counter reserves eleven draws per frame for the semantic choice, its repetition retry, and the nine residuals. The prior semantic columns occupy sixteen I32s per slot. At frame zero every entry is stale. EOS and residual choices leave this history intact.

## Predicting a frame

The text backbone runs three gated-delta layers followed by one full-attention layer, ten times. Every layer routes a row to eight of 256 packed experts and adds a separately gated shared expert. The recurrent scan visits each request's prompt span in order. Other projections can process unrelated rows together. Each span carries its resident slot and absolute position, so moving a request between packed rows preserves its recurrent and attention state.

The prompt groups selected tokens by expert once per layer. Gate/up reuses each input tile for both weight banks, fuses the activation product, and writes it in the original route order. Down uses that same route table. During prediction, dense Q8 projections share each packed weight across the live voices. The text and speech paths use the GGML linear motifs with their respective activation and output types.

Four shared acoustic layers and nine residual layers take the backbone state to a complete frame. Both stages unroll the same `fish.acoustic_layer` definition. During prompt replay, the backbone consumes row `t` and the tower reads known codes from row `t + 1`. It projects packed prompt rows in matrix tiles. During generation, the tower reads its labels from the sampler, projects across live voices, and draws the next code after each residual layer. The two attention stacks share the same storage convention. The text stack rotates half-pairs and the acoustic stack rotates adjacent pairs in the first 64 head components.
