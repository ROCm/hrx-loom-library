# Developing Pocket TTS

The [model overview](OVERVIEW.md) explains how to fetch and serve the
streaming preset, upload a voice, and play the resulting PCM. The
[program layout](program/README.md) describes the speech ABI 3 callbacks,
the learned speaker encoder, and the decoder.

## Build the provider packages

Build both representations and the standalone model reference from the
library root.

```sh
bazelisk build --config=amdgpu \
  //model/kyutai/pocket-tts:source \
  //model/kyutai/pocket-tts:archive \
  //model/kyutai/pocket-tts:reference
```

`source` retains the Loom and C++ sources and headers. `archive` supplies
relocatable bytecode. Each package contains a selected `model.json`, a
deployment `serve.json`, and the program files. The checkpoint, tokenizer,
and recordings retain their upstream acquisition descriptors. The build
does not need those assets. The `_noncommercial` target suffix selects the
four-voice package, for example `:archive_noncommercial`.

The generated `bazel-bin/model/kyutai/pocket-tts/reference.md` combines
the overview with option bounds and asset identities from the card.

## Acquire and test

The [numerical, text, and streaming state tests](test/README.md) need no
checkpoint.

```sh
bazelisk test --config=amdgpu //model/kyutai/pocket-tts/program/... //model/kyutai/pocket-tts/test/...
```

Provision the default installation once for the installed-service tests.
The test runner needs access to the fetched assets. It serves the freshly
built provider packages with those assets.

```sh
loom-fetch model/kyutai/pocket-tts/model.json --preset=streaming --output=../pocket-tts
bazelisk test --config=amdgpu --test_env=LOOM_MODEL_ASSETS="$(realpath ../pocket-tts)" \
  //model/kyutai/pocket-tts/test:speech_source_test \
  //model/kyutai/pocket-tts/test:speech_archive_test
```

The [checker](test/speech_check.py) compares seeded PCM across changing
request batches and reused rows. It covers multiple text chunks, playback
speed, voice reuse, cancellation, errors, and server shutdown. For the
four-voice variant, fetch `--preset=streaming-noncommercial` into a
separate directory, point `LOOM_MODEL_ASSETS` there, and select
`:speech_source_noncommercial_test` and `:speech_archive_noncommercial_test`.

## Install built bytecode

After building the archive and fetching its assets into the cache, use
the generated card to install the bytecode. Write the complete lock
outside Bazel's output tree.

```sh
mkdir -p .reports/pocket
PROGRAMS="$(realpath bazel-bin/model/kyutai/pocket-tts/archive)"
loom-fetch "$PROGRAMS/model.json" --offline --update-lock --lock-scope=all \
  --lockfile="$PWD/.reports/pocket/archive.lock.json" \
  --output="$PWD/.reports/pocket/archive"
```

The new lock includes the generated program bytes. Subsequent fetches
can use that lock without `--update-lock`.

## Register custom reference voices

An [uploaded voice](OVERVIEW.md#request-behavior) lasts until removal or
model unloading. To register a recording at every startup, add an entry
to `variants.<variant>.services.speech.voices` in the source card.

```json
{
  "narrator": {
    "file": {"path": "voice/narrator.wav", "origin": "https://example.org/reference.wav"},
    "content_type": "audio/wav"
  }
}
```

The preset admits up to 192 encoded blocks per reference. The speaker
encoder retains 32 floats per 80 ms of audio. The four request rows can
serve a larger cast. Admitting longer recordings also requires sufficient
context and rotary capacity. Check the license of each recording before
redistribution.

The authored lock covers external assets for both variants. Refresh it
after changing those assets. Program edits alone leave it unchanged.

```sh
loom-fetch model/kyutai/pocket-tts/model.json --update-lock --all-variants
```
