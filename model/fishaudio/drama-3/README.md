# Drama 3

The streaming preset synthesizes 44.1 kHz mono speech and batches independent requests as they arrive. Register a reference recording with its transcript, synthesize speech with optional directions and a seed, and reuse a completed take as dialogue history. [Fetch the model and synthesize speech](OVERVIEW.md)

The model owns speaker order, the teacher-forced prompt, acoustic sampling, and waveform decoding. The speech service owns admission, voice lifetimes, and delivery. The same saved voice can condition concurrent performances with different lines, directions, or dialogue histories. [Program layout](program/README.md)

The installed-service check exercises voice enrollment, concurrent streams,
and dialogue continuation after restart. A provisioned installation supplies
the weights and tokenizer. [Reference and requests](test/speech_check.py)

```sh
bazelisk test //model/fishaudio/drama-3/test:speech_archive_test --test_env=LOOM_MODEL_ASSETS=/path/to/drama-3
```
