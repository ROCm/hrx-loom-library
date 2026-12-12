# Octave KV cache quantization format motif

Target-neutral Loom format helpers for Octave KV 3-bit and 4-bit rotated
KV-cache compression (`head_size = 256`, `rope_dim = 64`), following the vLLM
`ROCM_OCTAVE` specification (`vllm/v1/attention/ops/rocm_octave.py`).

## Slot layouts per `(position, kv_head)`

| Variant | Bytes / slot | Keys (`256` dims) | Values (`256` dims) | Scales (`f16`) |
| --- | ---: | --- | --- | ---: |
| `octave_k3v3_compact` | `196` | `256` @ 3-bit planar (`64 + 32` B) | `256` @ 3-bit planar (`64 + 32` B) | `2` (`4` B) |
| `octave_k3v4` | `248` | RoPE `64` @ 4-bit (`32` B) + tail `192` @ 3-bit (`48 + 24` B) | `256` @ 4-bit nibble-packed (`128` B) | `5` (`10` B + `6` pad, 8 B-aligned) |
| `octave_k3v3` | `216` | RoPE `64` @ 4-bit (`32` B) + tail `192` @ 3-bit (`48 + 24` B) | `256` @ 3-bit planar (`64 + 32` B) | `5` (`10` B + `6` pad, 8 B-aligned) |

All transforms operate on subgroup-striped `vector<8xf32>` registers across
32 lanes (`8 dims/lane`), combining deterministic Rademacher sign flips,
Walsh-Hadamard FWHT rotation, Lloyd-Max `LUT3`/`LUT4` quantization with
norm-preserving `f16` block scales, planar `2+1` 3-bit packing via subgroup XOR
shuffles, and `16`/`32`-wide `f16` attention staging helpers.

## Register Layouts & Asymmetric Rotations

- **Contiguous (`dim = 8*lane + i`):** used by `octave_rotate_{64,256}`,
  `octave_unrotate_{64,256}`, `octave_store_slot_*`, and `octave_load_*`
  (`K`/`V` quantization and attention `O` unrotation).
- **Strided (`dim = lane + 32*i`):** used by `octave_rotate_{64,256}_strided`
  for in-register post-RoPE query (`Q`) rotation without an LDS transpose.
  `Q` vectors are never quantized or unrotated back to head space, so strided
  `unrotate_*` counterparts are intentionally omitted.
