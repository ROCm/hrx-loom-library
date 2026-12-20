# Pocket speech programs

The host providers implement speech ABI 3. Preparation opens the `model`
parameter scope once and shares that source across the registered stages. The
`text` tokenizer is an explicit runtime identity.
The weight policy preserves original BF16 and F32 tensors without repacking.

Control owns each request's text packets, phase, chunk, generation position,
and EOS decision. It groups compatible work into a packed cohort while each
request keeps a stable resident row. Enrollment records the Mimi encoder's
32 F32 values per 80 ms of reference audio. The published speaker contains a
frame count and those latents. The upload's waveform and encoder state can
then be released. A cold synthesis preloads BOS and the speaker latents into
its own FlowLM history. It can save the resulting numerical prefix on an
elastic device. A warm synthesis restores that prefix. Each performance
advances its own mutable decoder and sampler state.

Numerical commands compose FlowLM and Mimi with explicit checkpoint keys and
tensor layouts. Decoder activations use F32 channel/time order. FlowLM and
voice encoding retain F64 reductions. Mimi waveform decoding selects F32
reductions. A generation output row contains one F32 EOS score followed by
1,920 mono PCM16 samples and their tile status words. The startup fade writes
directly into the packed row. Retirement checks the live samples before the
server publishes them.

Batch membership separates transient packed rows from persistent request rows.
Every numerical wrapper receives offsets and strides. Zero parameter strides
share immutable weights. Request seeds remain 64-bit and sampling counters
include generation and text-chunk positions, so cohort reordering cannot
change a request's random stream. Unicode and sampling algorithms come from
the shared text and tensor motifs. Model geometry remains in these leaves.

The BUILD file names every provider and its direct dependencies. Source and
bytecode packages retain the same service contract and support
runtime linking and specialization. Concrete device targets come from serving
preparation. Numerical test leaves supply their own target and geometry.

`audio.loom` owns one-time CPU channel mixing, polyphase Kaiser resampling,
end-on-pause trimming, fade, and block padding. `voice.loom` validates resource
geometry and creates retained upload state from native decoded F32 input.
Only one codec block at a time enters the numerical work packet. `rotary.loom`
generates the model-wide rotary table at byte zero of conditioning.
Each resident speaker checkpoint uses a separate range sized for its voice frames.
The numerical commands copy the prefix through the shared
`sequence.copy_prefix_planes` template.
