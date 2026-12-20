# Pocket TTS

[Pocket TTS](https://huggingface.co/kyutai/pocket-tts) turns English text into
streaming speech. This Loom package implements its learned voice encoder,
FlowLM acoustic generator, and Mimi waveform decoder. The native service
returns mono PCM16 audio at 24 kHz. Native playback emits 1,920-sample blocks (80 ms).
It uses Kyutai's original BF16 checkpoint. Inference runs in Loom on an AMD GPU
through libamdf, with no Python model runtime or ROCm SDK.

## Fetch and speak

Use a Loom SDK with speech ABI 3. Fetch the streaming preset to install the default voices.

```sh
loom-fetch \
  https://raw.githubusercontent.com/ROCm/hrx-loom-library/main/model/kyutai/pocket-tts/model.json \
  --preset=streaming --output=./pocket-tts

loom-serve --model=./pocket-tts/model.json --device=amdgpu \
  --workers=4 --listen=127.0.0.1:8080
```

A library checkout can use `model/kyutai/pocket-tts/model.json` as the first
argument instead. Both workflows use the published source programs directly.
Users need no Bazel build or asset-preparation environment. The default package
has about 222 MB of original parameters, recordings, and tokenizer,
plus the small program files. Fetch reuses cached files and verifies the lock.
If Hugging Face requires approval, fetch identifies the model page and rechecks
access after approval. The
[SDK installation guide](https://rocm.github.io/hrx-system/loom/getting-started/acquiring-loom/)
provides Linux and Windows prerequisites and optional HF setup.

In another terminal, save a spoken sentence to a PCM file.

```sh
curl --fail-with-body http://127.0.0.1:8080/v1/audio/speech \
  -H 'Content-Type: application/json' \
  -d '{"model":"kyutai/pocket-tts","input":"Good day.","voice":"alba","seed":42,"response_format":"pcm"}' \
  --output=speech.pcm
```

The output is raw signed little-endian PCM16, without a WAV header. Specify the
sample rate and channel count when playing the file.

```sh
ffplay -nodisp -autoexit -f s16le -sample_rate 24000 -ch_layout mono speech.pcm
```

An HTTP client can consume audio as it arrives. HTTP reads can split or combine
model blocks, and closing the response cancels that request. Set `"speed": 1.5`
for pitch-preserving playback at one and a half times the native pace. Each
request accepts a rate from 0.25 to 4.0. The sample rate stays at 24 kHz as
the number of returned samples changes. Slow readers and cancellation leave other requests' histories unchanged.

## Voice variants and provenance

The `streaming` preset selects `english-three-voices`, with Alba, Marius, and Anna.
`streaming-noncommercial` selects `english-four-voices`, which adds Jean from
the noncommercial EARS collection. Acquire that preset into its own directory
and use the same serving command with its card.

All reference recordings come from the
[pinned Kyutai voice collection](https://huggingface.co/kyutai/tts-voices/blob/323332d33f997de8394f24a193e1a76df720e01a/README.md).

| Voice ID | Encoded blocks | Original reference | Recording license |
| --- | ---: | --- | --- |
| `alba` | 126 | [Alba MacKenna, Casual](https://huggingface.co/kyutai/tts-voices/resolve/323332d33f997de8394f24a193e1a76df720e01a/alba-mackenna/casual.wav) | CC BY 4.0 |
| `marius` | 126 | [Unmute voice donation, Selfie](https://huggingface.co/kyutai/tts-voices/resolve/323332d33f997de8394f24a193e1a76df720e01a/voice-donations/Selfie.wav) | CC0 |
| `anna` | 154 | [VCTK speaker p228](https://huggingface.co/kyutai/tts-voices/resolve/323332d33f997de8394f24a193e1a76df720e01a/vctk/p228_023_enhanced.wav) | CC BY 4.0 |
| `jean` | 123 | [EARS speaker p010](https://huggingface.co/kyutai/tts-voices/resolve/323332d33f997de8394f24a193e1a76df720e01a/ears/p010/freeform_speech_01_enhanced.wav) | CC BY-NC 4.0 |

At startup, CPU Loom downmixes and resamples each original reference to mono
24 kHz, applies the upstream end-on-pause policy, and pads complete blocks.
The learned encoder retains 32 floats for each 80 ms block of reference audio. The model becomes
ready after its declared voices are available. Fetch locks the original files.
Model initialization generates the rotary tables.

The original learned weights are
[`languages/english/model.safetensors`](https://huggingface.co/kyutai/pocket-tts/resolve/7f364c05d1be3faf2b234cdbe4cbb68a026d4218/languages/english/model.safetensors).
The English tokenizer comes from
[`kyutai/pocket-tts-without-voice-cloning`](https://huggingface.co/kyutai/pocket-tts-without-voice-cloning/resolve/00eac05ed3d16bdc3f6b5d598874019c34a89214/languages/english/tokenizer.json).
The model card records the checkpoint's CC-BY-4.0 license separately from the
voice-recording licenses. The architecture and preparation policy follow
[Pocket TTS revision ec569b2](https://github.com/kyutai-labs/pocket-tts/tree/ec569b2dd3fec4a601b391aace185791e92b3785).

## Request behavior

A request names a registered voice. On a device with elastic storage, its
first performance can cache a numerical prefix. Subsequent performances
restore it while keeping independent decoder history and sampling counters.
Registered speakers keep their compact encodings when device memory is reclaimed.
Stock voices are registered during model startup. Custom voices use the same
upload path.

```sh
curl --fail-with-body -H 'Expect:' \
  http://127.0.0.1:8080/v1/audio/voices \
  -F model=kyutai/pocket-tts -F id=narrator \
  -F 'file=@reference.wav;type=audio/wav'
```

After the response `{"id":"narrator"}`, use `"voice":"narrator"` in speech
requests. WAV, MP3, FLAC, PCM16LE, and F32LE share the transcription media path.
Raw samples require an explicit rate and channel count. The
[voice upload protocol](https://rocm.github.io/hrx-system/loom/serving/http-profiles/#voice-registration)
describes media types, removal, capacity errors, and cancellation. Audio is
processed once per registration. Synthesis needs no preparation scripts.

A fixed seed replays on the same target, including when concurrent request
membership changes. Sampling includes the complete 64-bit seed, generation
position, and text-chunk index. Equal seeds do not promise identical waveforms
across different implementations or device arithmetic.

Text preparation follows the English model's Unicode normalization,
punctuation, decimal-aware sentence grouping, and tokenizer-boundary rules.
The canonical preset admits at most 4,096 input tokens and 50 tokens per text
chunk. Every chunk is validated before device execution. An indivisible
oversized sentence fails explicitly. Each chunk starts with the same voice
prefix and fresh codec history while keeping the published audio stream continuous.
Pocket does not accept instruction text. Unknown voice IDs,
unsupported options, and excessive input return request errors.

The preset provides four resident request rows and four-row acoustic batches,
a 512-position FlowLM context, and 4,096 rotary positions. Geometry is validated
together. The context covers the voice, text, and bounded generation allowance.
Rotary capacity covers expanded codec positions. The preset accepts up to 192
encoded blocks per recording and 64 MiB of decoded F32 samples per upload.
Each name adds its compact encoding to the cast. Device memory for a reusable
prefix follows the speakers actually in use. The standalone generated
reference below lists exact parameter files, provider choices, option bounds,
and presets.
