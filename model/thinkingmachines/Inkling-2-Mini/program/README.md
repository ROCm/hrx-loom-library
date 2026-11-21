# Inkling device programs

The token embedding reads the original GGML Q8_0 vocabulary and the F32
`token_embd_norm.weight` from the target checkpoint. It writes one normalized
2304-element BF16 row per input token. The target input and each DSpark anchor
use the same function. A learned mask and an encoded image already supply
hidden vectors.

The embedding launch takes its live row count from a device buffer. The
enclosing command can replay it with a new count and can skip it by writing
zero. One workgroup carries an entire row through the reduction and stores
only the final vector.
