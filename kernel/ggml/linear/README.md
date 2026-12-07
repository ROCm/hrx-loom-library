# Quantized linear projections

These kernels expose launch ABIs for projections over GGML packed weights and
activation carriers. Reusable decoding belongs to the [format motifs](../../../motif/format/ggml/);
contraction and panel reuse belong to the [linear motifs](../../../motif/linear/ggml/).
The kernel leaf supplies launch geometry and publication through an explicit
buffer contract. Quantization is a separate operation composed by the caller.

Workload dimensions are arguments or specialization facts rather than shared
package-global capacity settings. Raw and prepared storage, live row count and
allocated capacity, and scalar or matrix arithmetic remain distinct contracts.
Each source documents its layouts, rounding, aliasing, and target requirements.
A concrete fragment implementation cannot be made portable merely by changing
its target flag.

The F16 and Q8_0 panels contract contiguous F32 activations against the
original output-major weights and publish F32 results. A subgroup owns one
output channel. Lanes read packets of 32 F16 coefficients when the width
permits, or eight coefficients for narrow F16 and Q8_0 rows. One weight
packet serves up to four activation rows. Q8_0 applies
the scale in each original 34-byte weight block. Its residual entry adds one
F32 value per live output element before storing the result. The residual and
result have the same row-major shape. F16 can add a broadcast F32 bias per
output channel as it publishes. Its biased entry accepts F16 or F32
activation rows. F16 rows widen at the load and preserve the F32 reduction
order. Its row span lets one count describe several
frames per stream. Both grid axes can stride within the caller's workgroup
budget.

For F16, `ggml_f16_f32_row_workload` returns the direct workgroup count,
the number of 32-coefficient packets per input row, and the counted-panel
entry count. Launch the vector and panel entries with those results. A zero
workload skips that entry. A single row of whole packets uses four independent
output subgroups per workgroup when the budget covers the matrix. Each lane
reads two packets per iteration. The counted panel handles all other rows,
including narrow widths and grids that need to stride.

The small Q5_K/F16 entries fix a physical 16- or 32-row F32 input bank.
Configuration supplies an enabled bit, K/N, and channel interleaving; execution
supplies K/N, interleaving, and disjoint input/weight/output buffers. Zero
disables the dispatch. Every physical row is initialized, even when fewer rows
contain live requests. A worker shares one encoded K256 weight block across
all rows and keeps F32 accumulators across the full contraction. Its 64-channel
tiles use at most 512 groups for the admitted N range. Raw and channel-eight
storage share one implementation; the caller's stage shape selects the entry.

The small scenario checks independent byte decoding, exact input preservation,
output guards, tails, and F16 conversion. The manual `q5_k_f16_small_stress`
scenario benchmarks complete projections with a nonzero analytical oracle;
large allocations and scalar reference contractions stay out of normal CI.

The paired Q5_K/F16 entry consumes two weight banks and publishes SwiGLU
directly. Its configuration supplies capacity, K/N, channel interleaving, and
a positive worker budget. Execution receives the live row count and operands;
zero live rows preserve output even when the capacity grid is nonempty.
Workers traverse 256-row/128-channel tiles, retaining the same 64 KiB shared
allocation across tiles. The shared motif owns operand staging and arithmetic;
the kernel owns the wave32 ABI and launch policy. Raw and channel-eight weights
need no persistent expanded representation.

`q6_k_f16_matrix.loom` exposes overwrite and in-place residual projections
for F16 input rows, raw Q6_K weights, and F32 output. Its 256-row/256-channel
matrix schedule uses the same capacity/budget ABI as paired Q5, with 64 KiB
of worker-local staging and a bounded grid. The independent scalar oracle
rounds reconstructed weights to F16 before its F64 dot; scenarios cover both
publication modes, live/capacity differences, tails, and worker reuse.

`q6_k_f32_panel.loom` exposes overwrite and residual projections for up to
32 live F32 rows. Configuration receives the sampled live count, K/N, and a
positive worker budget; execution receives the device count buffer, K/N, and
the three operand buffers. The count remains equal to the sample until
completion. Zero rows launch no work. Workers traverse 16-row/48-channel tiles
in a flattened grid capped by the budget, so increasing output dimensions
does not require an unbounded dispatch. The caller selects its budget from
device capacity and useful resident work; the API's 10,000-group limit is an
admission bound, not a tuning recommendation.

The panel's ordinary scenario covers unpadded rows and channels, a maximum-K
reduction, and tile traversal with one or two workers. Its separately selected
`q6_k_f32_panel_stress` target provides a configurable full-projection benchmark
and an exact analytical check, without adding large allocations or reference
contractions to the ordinary test run.

The Q4_K and Q6_K F32 panel files also expose four/eight-row entries with
configuration `(K, N, worker_budget)` and execution `(K, N, input, weight,
output)`. Their row bank is part of the entry's contract, without a device
count buffer. The 512-workitem workers share K1024 activation panels across
64 Q4 or 48 Q6 output channels, then stride through further channel tiles.
They accept exact-sized buffers, mask tails, and retain F32 arithmetic. One
shared scenario family checks both formats and row banks against independent
byte decoding with F64 accumulation, including repeated worker assignments.

The Q6_K/Q8_1 x4 panel entries bound their grid with a positive workgroup budget
supplied by the caller. Groups stride through output tiles instead of growing
the grid with the vocabulary. M1/M2/M3/M4 retain four channel panels, M8 retains
two, and M32 retains one; these entries fix the accumulator bank while K, N,
and the budget remain values. The same contraction uses eight logical 32-lane
clusters in a 256-workitem group on either 32- or 64-lane subgroups. Composition
owns the deployment budget and row partition; the kernel clamps the budget to
useful tiles and masks channel tails before accessing storage.

Small independent scalar-byte references check packed arithmetic and complete
storage. Larger stress workloads use analytical results where a full reference
contraction would dominate the test. The [test package](test/) owns shared
oracles; [component authoring](../../../docs/component-authoring.md) explains
production/test separation and the standard workflow.
