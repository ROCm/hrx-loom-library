# Moonshine checks and independent reference

`numerics_test.loom` uses closed-form F64 expressions for shared-weight projection
and frame normalization; it does not reuse the device reduction loop.
`state_test.loom` checks two resident histories through lookahead, reordered batch
membership, and EOF. Their benchmark declarations name these same bounded
workloads without claiming measured performance.

The model kernels omit authored targets and specialize for the selected device.
The checked kernels have no GFX11-specific matrix layout or subgroup-width
requirement; the AMDGPU execution profile owns device selection.

`transcription_check.py` exercises current built model programs through the real
HTTP server. Bazel supplies the card, acquisition lock, providers, checker,
server, test helpers, and small PCM/reference files. The caller supplies runtime
assets through `LOOM_MODEL_ASSETS`; full checkpoints never enter action inputs,
runfiles, or retained test outputs. The `transcription_source_test` and
`transcription_archive_test` targets use normal Bazel caching. They are explicit
`manual` targets because their runner needs provisioned assets and an AMDGPU device.
The [developer workflow](../README.md) shows asset provisioning and full-service
invocation; the [shared development guide](../../../../docs/development.md#build-and-check)
owns ordinary component tests and benchmarks.

Source and archive cases use the same exact reference. The checker
verifies the input PCM digest, uploads the audio with deliberately odd HTTP
chunk boundaries, and compares the JSON `text` field verbatim. Some SDKs also
return a `timings` object. The checkpoint-free `transcription_check_test` covers
both response shapes, malformed metadata, and transcript mismatches.

The checker waits for the server to shut down before publishing success.
Bazel retains server diagnostics and a `result.json` containing the model path,
device, observed audio digest, and checked text. Request timings stay out of
this result. A failed request or shutdown leaves diagnostics without a successful
result. The outer runner or operator owns interruption and hang detection.

The acquisition lock is a trusted cache identity for provisioned weights and
tokenizers. Tests do not verify those bytes. Updating the lock, model card,
program outputs, runtime, or other declared test inputs invalidates the result;
external asset edits without a lock update intentionally do not. The recorded
oracle hashes below describe the independent reference's provenance. They are
not rescanned on every regression run.

## Audio and oracle provenance

`short.pcm` is 61,440 mono PCM16LE samples at 16 kHz (122,880 bytes).
Its SHA256 and exact expected transcript/token IDs are in
[reference.json](reference.json). The text is:

> Good day, streaming speech should remain clear when the listener interrupts.

The audio was synthesized independently with Pocket TTS 3.3.0, seed 20261014,
using Kyutai's original English weights and the
[Casual voice reference by Alba MacKenna](https://huggingface.co/kyutai/tts-voices/blob/323332d33f997de8394f24a193e1a76df720e01a/alba-mackenna/casual.wav).
It is synthetic speech, not an authentic recording of the speaker.
The voice reference is [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/),
as recorded in the
[pinned voice catalog](https://huggingface.co/kyutai/tts-voices/blob/323332d33f997de8394f24a193e1a76df720e01a/README.md).
Transformations are synthesis, 24-to-16 kHz polyphase resampling, and
ties-to-even rounding to PCM16. The reference waveform itself is not included.

The transcript comes from a separate eager F32
`MoonshineStreamingForConditionalGeneration` decoder in Transformers 5.19.0,
using the exact PCM bytes after conversion to F32 and division by 32768.
An independent incremental encoder fed 320-frame chunks; sequential greedy
decoding ran every 6,400 frames and at EOF. BOS/EOS are retained in recorded
token IDs and skipped in rendered text. The final exact sequence was also
checked against a separate draft-verification path. The ASR result begins
`Good day,`; the synthesis prompt begins `Good day.`. The latter is not used
as the expected transcript.

The compact record preserves model revisions, asset hashes, dependency
versions, the original oracle report/script hashes, and preprocessing hashes.
No performance result is inferred from that CPU oracle or this endpoint test.
