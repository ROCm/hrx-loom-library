# Fish Audio Drama 3

Drama 3 turns stage-directed dialogue into mono speech at 44,100 Hz. A reference recording sets the voice, and previously synthesized speech can condition a later request. Each 2,048 samples correspond to one semantic code and nine residual acoustic codes. The service streams the first frame as soon as it is decoded. During sustained speech it can combine several prediction batches into one waveform delivery.

The predictor keeps a sixteen-frame ring of acoustic codes with each live stream. It feeds them directly to both the next prediction and the waveform decoder, even as requests enter or leave a batch. Each audio delivery carries its actual sample count. A request that asks for a reusable take also receives its accepted acoustic codes.

## Synthesize speech

Use a Loom SDK with speech service version 5. From this checkout, fetch the streaming preset and start the service.

```sh
loom-fetch model/fishaudio/drama-3/model.json --preset=streaming --output=./drama-3
loom-serve --model=./drama-3/model.json --device=rdna://0 --workers=12 --listen=127.0.0.1:8080
```

The default `streaming` preset selects `english-acoustic-q8`. At model load the GPU packs the acoustic predictor's projection weights into Q8_0 blocks. This reduces resident weight memory and speeds up synthesis. For the checkpoint's original F16 acoustic projections, select `--variant=english`. Both variants use the same GGUF, tokenizer, voice references, and portable takes. Switching acoustic precision can change how the speaker delivers a line, even with the same seed.

The streaming preset admits eight active synthesis requests by default. To change it, set `fish.request_capacity` in the installed card under `variants.<variant>.services.speech.config` and reload the model. For example, the following config admits sixteen readers with the Q8 acoustic profile.

```json
{"fish.acoustic.q8": true, "fish.request_capacity": 16}
```

A free row can start speaking while other requests continue. Additional requests wait for a row. A larger capacity can shorten the wait for first audio during a burst and reserves more GPU workspace. The registered voice collection has its own lifetime and can serve any of these requests.

Both profiles store the expert routing weights, learned normalization gains, and recurrent decay and bias coefficients in BF16. All 21,369,984 values are exactly representable in the pinned checkpoint. This saves 40.76 MiB of weight payload while preserving the F32 inputs to scoring, normalization, and recurrence.

```sh
loom-fetch model/fishaudio/drama-3/model.json --preset=streaming --variant=english --output=./drama-3-f16
```

Register a reference recording and the exact words heard in it. The model resamples and encodes the recording once. The first line spoken with that voice can cache the shared start of the prompt on the device. If memory pressure evicts it, the next line can rebuild it from the registered voice. A new line can add different speakers and prior dialogue. Save the returned `take` to use the same voice after restarting the service.

```sh
curl --fail-with-body http://127.0.0.1:8080/v1/audio/voices \
  -F model=fishaudio/drama-3 -F id=guide -F return_take=true \
  -F 'transcript=Thank you for joining us.' -F 'file=@guide.wav;type=audio/wav'
```

Request a directed line with native PCM delivery. Each `speech.audio.delta` event carries base64 PCM16LE. With `return_take` enabled, the final `speech.audio.done` also carries a base64 take containing the acoustic codes and performed text.

```sh
curl -N --fail-with-body http://127.0.0.1:8080/v1/audio/speech \
  -H 'Content-Type: application/json' \
  -d '{"model":"fishaudio/drama-3","voice":"guide","input":"[warmly] Good evening. Come in.","seed":7,"stream_format":"sse","response_format":"pcm_native","return_take":true}'
```

Set `speed` between 0.25 and 4 to change playback duration while retaining pitch. For example, `"speed": 1.5` emits two thirds as many samples at the same 44.1 kHz. Each request chooses its own speed. Stage directions still control how the model performs the line, and the returned take preserves that original performance.

The deployment's `context_capacity` defaults to 16,384 positions and can be set up to the checkpoint's 262,144. The prompt shares this window with generated audio. It includes the selected voices, prior takes, directions, and input text. Each generated position adds 2,048 samples at 44.1 kHz before playback speed adjustment. An utterance can use the remaining window until Fish emits its end token. Device-backed KV storage grows as the request uses it.

The final SSE event reports `usage.prompt_positions`, `usage.generated_positions`, and `usage.context_capacity`. A completed performance reports `finish_reason: "stop"` and can return a take. When generation fills the window, the stream delivers the available audio and reports `"length"`. An incomplete performance has no replayable take. A prompt that already fills the window is rejected before synthesis with the measured prompt size and configured capacity.

For a dialogue, pass the registered IDs in the order used by the script. Both speakers perform in one continuous stream.

```json
{"model":"fishaudio/drama-3","voice":["guide","reader"],"input":"<|speaker:0|> Ready?\n<|speaker:1|> Let's go.","response_format":"pcm_native"}
```

Each request can choose a new order. Registered voices occupy the first positions, followed by portable `references`, up to sixteen in total. The registry can hold a larger cast. A tag in a registered speaker's transcript follows that speaker when it moves. Saved multi-speaker dialogue in `history` keeps its authored turns, so replay it with the corresponding speaker order.

A client can save a completed take and pass it in `history` on a later request, including after a server restart. The `references` list supplies portable speaker references in order. A registered voice ID belongs to its running service instance. Concurrent requests own their own RNG, acoustic state, and waveform filter history. A short performance can finish while a longer one continues.

## Implementation

The service owns request admission, output credit, and stream delivery. The model supplies the prompt and acoustic programs, source-specified launch sizes, and persistent state for each live performance. A shared recurrent and attention backbone processes packed prompt rows and generates one new acoustic frame per active performance. The learned waveform decoder and reference encoder use the library's temporal filters. Sampling, gated-delta updates, quantized matrix tiles, PCM channel mixing, and sample-rate conversion also come from library components.

The preset pins the text tokenizer and a GGUF with Q8 dense backbone projections, routed Q4_K experts, and F16 acoustic weights. The acquisition lock records both asset identities. The original model and this GGUF carry the Fish Audio Community License 1.0. [Model card](https://huggingface.co/fishaudio/drama-3) · [Checkpoint](https://huggingface.co/Jmica/Drama-3-GGUF)
