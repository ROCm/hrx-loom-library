# Fish Audio Drama 3

Drama 3 turns stage-directed English dialogue into mono speech at 44,100 Hz.
A reference recording sets the voice. A completed performance can condition a
later request, even after restarting the server.

## Synthesize speech

Use a Loom SDK with speech ABI 3 and an AMD GPU. The streaming preset fetches
the tokenizer and a 25.6 GB GGUF. From a checkout, use
`model/fishaudio/drama-3/model.json` in place of the URL.

```sh
loom-fetch \
  https://raw.githubusercontent.com/ROCm/hrx-loom-library/main/model/fishaudio/drama-3/model.json \
  --preset=streaming --output=./drama-3
loom-serve --model=./drama-3/model.json --device=amdgpu --listen=127.0.0.1:8080
```

Register a recording you have permission to use. Supply the words heard in
it as the transcript. The service returns an ID and, if requested, a portable
speaker reference in the `take` field.

```sh
curl --fail-with-body http://127.0.0.1:8080/v1/audio/voices \
  -F model=fishaudio/drama-3 -F id=guide -F return_take=true \
  -F 'transcript=Thank you for joining us.' -F 'file=@guide.wav;type=audio/wav'
```

Request a directed line and a reusable recording of the performance.

```sh
curl -N --fail-with-body http://127.0.0.1:8080/v1/audio/speech \
  -H 'Content-Type: application/json' \
  -d '{"model":"fishaudio/drama-3","voice":"guide","input":"[warmly] Good evening. Come in.","seed":7,"stream_format":"sse","response_format":"pcm_native","return_take":true}'
```

Each `speech.audio.delta` event carries base64 PCM16LE. On a complete
performance, `speech.audio.done` includes a base64 `take` containing the
performed text and acoustic codes. The first frame can stream as soon as it
is decoded. During sustained speech the service can combine several frames
into one delivery.

Set `speed` between 0.25 and 4 for pitch-preserving playback. A speed of
1.5 emits about two thirds as many samples at the same sample rate. Stage
directions control the performance. Playback speed affects the waveform
delivery and leaves the acoustic codes in a take unchanged.

## Reuse voices and dialogue

For two speakers in one continuous performance, register both voices and
list their IDs in the order used by the script.

```json
{"model":"fishaudio/drama-3","voice":["guide","reader"],"input":"<|speaker:0|> Ready?\n<|speaker:1|> Let's go.","response_format":"pcm_native"}
```

The first speaker positions come from `voice`, followed by portable speaker
takes in `references`. A request can use up to sixteen speakers. A tag in a
registered speaker's transcript follows that speaker when it moves.
Performance takes in `history` keep their authored turns, so use the same
speaker order as the saved dialogue.

Voice IDs belong to a running server. To continue after a restart, send the
enrollment takes in `references` and the previous performances in `history`.
While a voice is registered, the server can cache the start of its prompt
on the device. If memory pressure evicts the checkpoint, the next request
can rebuild it from the registration.

## Choose precision and memory placement

The `streaming` preset selects `english-acoustic-q8`. At load time, the GPU
packs the acoustic predictor's F16 projections into Q8_0 blocks. To keep
the original F16 projections, add `--variant=english` to the fetch command.
Switching acoustic precision can change the performance even with the same
seed. Both variants share the checkpoint, tokenizer, and take format. Both
use Q8_0 dense backbone projections, Q4_K routed experts, and BF16 storage
for the router, normalization, and recurrent coefficients.

By default all expert weights stay on the GPU. On a device that supports
GPU access to system RAM, edit the installed card's
`variants.<variant>.services.speech.config` before starting the server.

```json
{
  "fish.acoustic.q8": true,
  "fish.request_capacity": 4,
  "fish.experts.host_layers": 35,
  "fish.experts.retained": 8
}
```

| Setting | Default | Effect |
| --- | ---: | --- |
| `fish.request_capacity` | 8 | Maximum active requests. Additional requests wait for a row. |
| `fish.experts.host_layers` | 0 | Place the last 0–40 layers' routed experts in GPU-visible host RAM. |
| `fish.experts.retained` | 16 | Keep 0–256 experts per host layer in GPU memory. Zero reads the host weights directly. |

Each host layer uses 432 MiB of RAM. With retention enabled, the GPU keeps
the selected experts in their original encoding and shares one overflow
area across layers. In the example, the first five layers stay resident
and the other 35 use about 14.8 GiB of host RAM. The shared GPU cache
occupies about 891 MiB including overflow. Allow additional GPU memory
for the remaining weights, request state, and workspace. A cache miss
transfers weights across the host link.

For a compatible Vulkan device, list the available devices and select
fixed pool backing. Substitute a listed URI to choose a specific GPU.

```sh
loom-run --list_devices=vulkan
loom-serve --model=./drama-3/model.json --device=vulkan --pool_backing=fixed --listen=127.0.0.1:8080
```

## Context and completion

The deployment's `context_capacity` defaults to 16,384 positions and can
be set up to 262,144. The selected voices, prior takes, directions, and text
share the window with generated audio. Each generated position represents
ten acoustic codes and 2,048 samples before playback adjustment. Concurrent
requests have independent sampling, attention, and waveform histories.

The final SSE event reports `usage.prompt_positions`,
`usage.generated_positions`, and `usage.context_capacity`. A completed
performance reports `finish_reason` of `"stop"` and can return a take. At
the context limit, the stream delivers the available audio and reports
`"length"` without a take. A prompt that fills the window is rejected
before synthesis with the measured prompt size and configured capacity.

## Checkpoint and license

The acquisition lock pins the [tokenizer](https://huggingface.co/fishaudio/drama-3)
and [GGUF](https://huggingface.co/Jmica/Drama-3-GGUF). The model and its
weights are covered by the Fish Audio Community License 1.0.
