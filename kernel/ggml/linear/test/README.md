# Packed projection checks

These private launch adapters exercise the reusable projection schedules under
caller-owned row capacities, storage layouts, and target facts. Scalar-byte
oracles decode the original records independently of prepared layouts and
native matrix fragments. Small general inputs check arithmetic; nonzero
analytical workloads retain correctness coverage at larger extents.

Model tests reuse the same test-only references for fused epilogues and protocol
boundaries. They supply their own launch adapters without pulling references
into production providers. Complete comparisons preserve inactive rows, guards,
and immutable inputs even when live results have an explicit numerical bound.

The planar projection scenario checks all five weight formats with exact-sized
input and weight buffers and an extra output row. Its 5,376-input Q4_K case
assigns 224 partial-sum slots to 192 workitems. The five live results in the
last output channel all require a second visit by the first workitems.

The optional
`//kernel/ggml/linear/test:planar_projection_stress` target checks the same
projection at full layer widths. Q5_K and Q8_0 both cover 4,096 × 2,560
(input × output channels). Q5_K also covers 2,560 × 8,192. Q8_0 covers
both 4,096 × 6,656 and its transpose. Four and five live tokens exercise
one and two token tiles respectively.

For timing, run the linked module’s `@planar_projection_scores` benchmark
with both workgroup budgets at the same shape and encoding. For example,
at four tokens and 6,656 Q8_0 output channels, a 640-group budget makes
each group reuse its activation tile across ten or eleven weight columns.
A 10,000-group budget assigns one group per column. The signed weights,
row scales, complete output, and untouched guard row are checked in both
configurations.

Source overviews explain oracle independence and numerical acceptance;
scenarios own workload fanout. The [development guide](../../../../docs/development.md#build-and-check)
covers execution profiles, optional instrumentation, stress selection, and
benchmark measurements.
