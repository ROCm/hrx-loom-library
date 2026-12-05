# Streaming audio playback

The playback stage consumes native mono PCM16 blocks on the device. A producer supplies the playback rate, the cumulative native sample position, a resident history range per stream, and the live portion of its latest block. Each row may use a different rate. The output contains the producer metadata prefix (such as a decoder EOS score), a four-byte nonfinite status, and the signed little-endian PCM samples ready to publish.

The host and device share a sample clock. The host computes a compact transfer range before dispatch. The device aligns short overlapping stretches of native speech by waveform similarity and crossfades them at the original pitch. A final block can contain zero new samples and drains the overlap once. Use a 512-sample hop with 44.1 kHz audio and a 256-sample hop with 24 kHz audio. The producer can publish its original PCM directly when every row requests native speed.
