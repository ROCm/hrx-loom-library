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
projection at 2,560 × 8,192 and 4,096 × 2,560 (input × output channels).
Its four- and five-token workloads cross the four-row tile boundary. For
timing, run the linked module’s `@planar_projection_scores` benchmark with
the two budgets at the same shape. The 512- and 10,000-workgroup budgets
change how many output panels a worker visits while keeping the packed
weights, activation scales, and analytical oracle identical.

Source overviews explain oracle independence and numerical acceptance;
scenarios own workload fanout. The [development guide](../../../../docs/development.md#build-and-check)
covers execution profiles, optional instrumentation, stress selection, and
benchmark measurements.
