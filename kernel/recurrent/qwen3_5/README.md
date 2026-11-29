# Qwen3.5 recurrent kernels

`gdn_decode.loom` owns the single-token Gated DeltaNet convolution transition.
One 32-thread workgroup owns each query head, key head, or 32-channel value-head
quarter. The same launch publishes shifted convolution history and the query
and key inverse norms, replacing three separately launched operations.

The public Qwen3.5 family fixes 16 query heads, 16 key heads, 128 channels per
head, and four F32 convolution taps. Its value-head count is 16, 32, 48, or 64;
the kernel configuration specializes that count and derives the complete
channel width, workgroup grid, recurrent-state extent, history origin, and
per-layer stride. Adding a supported model size is therefore a configuration
value rather than another kernel.

The launch consumes the family's trusted one-token work record and forkable
row-origin table. State consists of the value-head recurrence matrices followed
by three time-major F32 history rows for each layer. Fresh rows read zeros.
Continued rows read their selected source slot. On a committing span the kernel
writes the shifted history into the destination, which can alias the source.
Read-only verification (bit 2 of the span flags) emits activations and inverse
norms while preserving both state slots. Multi-token spans retain their
separate span-aware path in the calling program.

The adjacent test uses an independent sequential oracle and covers every
value-head geometry, fresh and continued rows, aliased and forked publication,
inactive work, immutable operands, and complete state storage. See
[component authoring](../../../docs/component-authoring.md) for the shared
workflow.

## Publishing scaled F16 projection input

The recurrent gate can write the projection's scaled F16 input directly.
The caller supplies the token count, the number of trained value heads, F32
recurrent values and gate logits laid out as `[token, head, channel]`, and
the 128 learned channel weights. The third
I32 word of each four-word token record selects live rows. An empty token
batch launches zero workgroups.

```loom
kernel.launch @qwen35_gdn_gate_scaled_f16[%tokens](%value_heads, %tokens, %info, %raw, %weights, %logits, %scales, %packed) : [index](index, index, buffer, buffer, view<128xf32>, buffer, buffer, buffer)
```

For each live row the kernel applies RMS normalization with epsilon 1e-6
to each head independently. It multiplies the normalized channels by their
learned weights and the SiLU of their logits, then packs all heads using one
GGML power-of-two scale. The projection receives the contiguous F16
row and its F32 pair of packing scale and inverse scale. A live all-zero
row uses unit scales. Choose the entry according to how the projection
reads inactive rows. Both take the arguments shown above.

| Entry | Packed values in an inactive row | Scale and inverse | Consumer |
| --- | --- | --- | --- |
| `@qwen35_gdn_gate_scaled_f16` | Retains previous contents | 0, 0 | Projection that skips inactive rows |
| `@qwen35_gdn_gate_scaled_f16_zero_padded` | Writes positive zero to every channel | 1, 1 | Dense projection that reads every verifier slot |

The packed output and scale pairs occupy disjoint storage, separate from
the read-only inputs.

Keeping the gated values in registers through the row maximum removes one
F32 write and two F32 reads per live channel. Each workgroup handles whole
rows in a grid-stride loop. It budgets four workgroups per reported execution
unit, or up to 512 workgroups when the deployment omits that count. Both
entries cover head counts 16, 32, 48, and 64 with any token count.
The checked benchmarks cover every head count, signed gates, an outlier in
the final head that rescales the entire row, inactive inputs containing
NaNs, and live zero rows.

The opt-in `gdn_gate_scaled_f16_stress` target exercises all four head
counts at 1, 33, 128, and 1,024 token slots. The masked workload fills every
slot. The zero-padded workload leaves every second slot inactive. The
`@gated_scaled_f16_shapes` and `@zero_padded_scaled_f16_shapes` benchmarks
each measure one dispatch through completion and can check every packed
channel and scale against a closed-form reference. Build
`:gdn_gate_scaled_f16_stress_benchmark_module` and select the desired
benchmark on the device. See the
[benchmark workflow](../../../docs/development.md#check-a-kernel-and-inspect-its-cost).

## Publishing planar Q8 projection input

Use `@qwen35_gdn_gate_q8_1` when the next projection consumes GGML planar
Q8_1 activations. It takes the same raw values, weights, gate logits, and
token records as the scaled F16 entry. Both the launch configuration and
kernel body receive the trained head count and the number of token rows.

```loom
kernel.launch @qwen35_gdn_gate_q8_1[%value_heads, %tokens](%value_heads, %tokens, %info, %raw, %weights, %logits, %packed) : [index, index](index, index, buffer, buffer, view<128xf32>, buffer, buffer)
```

Allocate a disjoint output buffer with 160 bytes per head per token. The
first plane holds four blocks of 32 signed codes per head. The second holds
a pair of F32 values per block, the scale rounded through F16 and the signed
sum of the codes. An inactive token clears both planes for its row. A
zero-token launch preserves the entire output.

Normalization spans all 128 channels of a head. Quantization uses a separate
scale for each group of 32 channels. On subgroups with at least 16 lanes,
four adjacent lanes already hold each complete quantization block after
gating. They write it directly from registers. Shorter subgroups assign
a full head to each lane and use the same GGML format. Up to 64 rows run
in parallel per group of heads. Larger batches reuse the channel weights
across rows and need no device compute-unit count. The caller chooses the
projection format. Its batch threshold stays in the model program.

The checked `@gated_q8_shapes` benchmark in `gdn_gate_q8_1_stress` covers
all four head counts at 1, 4, 16, 17, 63, 64, and 129 tokens, including a
partial final trip through the row loop. The ordinary
`gdn_gate_q8_1_checks` suite compares every output byte with a scalar
reference, including signed rounding boundaries, masked rows, and the
scale and sum read by the projection.
