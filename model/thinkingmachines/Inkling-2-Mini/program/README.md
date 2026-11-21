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

The attention input projection reads the five original Q8_0 matrices in one
launch. It writes 8,576 BF16 values per live token in query, key, value,
gate, and relative-position order. Full attention and recurrent messages can
supply separate query, key, and value inputs. Gate and relative position use
the query input. Each subgroup decodes one weight row across consecutive tokens.
The `inkling.attention.panel` config sets the maximum rows sharing each read.

The router assigns eight distinct experts to each token. Expert panels collect
up to eight tokens using the same expert across the whole live packet. Both
expert projections read this work list and write to the original token and
choice. Each quantized weight packet can serve all occupied rows of its panel.

For `n` live rows, the plan holds 128 temporary counts and 128 lists of up to
`n` packed row/choice indices. The public work list starts at word
`128 + 128 * n` with the panel count. A ten-word panel contains the expert
ID, its number of occupied rows, and eight packed indices. Reserving
`128 + n` panels covers all eight assignments per row plus per-expert
rounding. The empty and single-token paths leave this storage untouched.
