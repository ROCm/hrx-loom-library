# Developing Drama 3

[Fetch the model and synthesize speech](OVERVIEW.md) explains voice
registration, dialogue history, and expert placement. The [program
layout](program/README.md) describes the acoustic predictor, waveform
decoder, and speech ABI 3 callbacks.

Build the source and bytecode packages from the library root. The same
provider graph supplies both forms. These targets and the numerical tests
need no checkpoint.

```sh
bazelisk build --config=amdgpu //model/fishaudio/drama-3:source //model/fishaudio/drama-3:archive
bazelisk test --config=amdgpu //model/fishaudio/drama-3/program/...
```

For the [installed-service tests](test/speech_check.py), provision the
pinned GGUF and tokenizer once. The test runner needs access to that
installation and enough GPU memory for the fully resident F16 control.

```sh
loom-fetch model/fishaudio/drama-3/model.json --preset=streaming --output=../drama-3
bazelisk test --config=amdgpu --test_env=LOOM_MODEL_ASSETS="$(realpath ../drama-3)" \
  //model/fishaudio/drama-3/test:speech_source_test \
  //model/fishaudio/drama-3/test:speech_archive_test
```

Each test starts the server sequentially with six configurations. It
compares the default Q8_0 and original F16 acoustic projections against
their own resident controls. The host-backed cases place 35 expert layers
in RAM with eight retained experts per layer or direct reads. The checks
compare seeded PCM and portable takes, including dialogue after a restart.
They also exercise concurrent requests, cancellation, and voice reuse.
An independent acoustic-code fixture covers enrollment. These checks
establish replay and placement parity on the selected device.
