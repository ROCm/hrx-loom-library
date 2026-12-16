# Qwen4 tests

The [storage tests](storage_test.loom) exercise the real allocation plan without loading weights. The same target runs the [shared Qwen service tests](../../../../program/text/qwen3_8/test/storage_test.loom) for page geometry and endpoint growth.

The [expert tests](expert_test.loom) exercise both matrix and four-route schedules. FP8 and Q8_0 fixtures have the same exact residual after cancellation, so premature scale rounding changes the expected output.

The [recipe tests](recipe_test.loom) cover both GGUF directories, including
every layer transition. The [packed projection tests](packed_projection_test.loom)
compare both activation modes on a compact capture with concurrent readers.
