# Block-scaled matrix operands

`block_scaled::decode(payload, scale)` produces sixteen consecutive BF16 values. The caller supplies the payload and the low eight bits of its block scale. This lets a kernel read separate data and scale tensors directly, including when several matrix tiles share them.

| Payload | Scale | Sixteen-lane packet |
| --- | --- | --- |
| NVFP4 E2M1 | E4M3 | Two words, with the earlier value in the lower nibble of each pair. One scale covers the packet. |
| MXFP8 E4M3 | E8M0 | Sixteen FP8 values. Two adjacent packets use the same 32-element block scale. |

`e8m0_scale(code)` returns the FP32 multiplier when a consumer applies it after a packet dot. Code zero denotes `2^-127` and code 255 denotes NaN.

The encoded block scale is applied before publication to BF16. The NVFP4 product fits exactly in F16, which also provides a native decode path on RDNA. The MXFP8 encoding carries the exponent scale directly into Loom's decode operation. Tensor-level factors such as a per-expert scale stay with the consuming projection. Its arithmetic determines when those factors meet the accumulation and where the result rounds.
