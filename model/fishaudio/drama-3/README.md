# Drama 3

The streaming preset synthesizes 44.1 kHz mono speech for up to four concurrent requests. Register a reference recording with its transcript, synthesize speech with optional directions and a seed, and reuse a completed take as dialogue history. [Fetch the model and synthesize speech](OVERVIEW.md)

The model owns speaker order, the teacher-forced prompt, acoustic sampling, and waveform decoding. The speech service owns admission, voice lifetimes, and delivery. The same saved voice can condition concurrent performances with different lines, directions, or dialogue histories. [Program layout](program/README.md)

The installed source and archive checks enroll a synthesized reference and
compare its four code frames with the pinned audio.cpp implementation. They
render two lengths alone and together, disconnect after first audio, and
continue a saved performance on a fresh server. A provisioned model
installation supplies the weights and tokenizer.

```sh
bazelisk test //model/fishaudio/drama-3/test:speech_archive_test --test_env=LOOM_MODEL_ASSETS=/path/to/drama-3
```
