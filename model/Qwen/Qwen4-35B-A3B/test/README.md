# Qwen4 tests

The [storage tests](storage_test.loom) exercise the real allocation plan without loading weights. The same target runs the [shared Qwen service tests](../../../../program/text/qwen3_8/test/storage_test.loom) for page geometry and endpoint growth.

The [expert tests](expert_test.loom) exercise both matrix and four-route schedules. FP8 and Q8_0 fixtures have the same exact residual after cancellation, so premature scale rounding changes the expected output.

The [recipe tests](recipe_test.loom) cover both GGUF directories, including
every layer transition. The [packed projection tests](packed_projection_test.loom)
compare both activation modes on a compact capture with concurrent readers.

## Full model checks

Each preset has a manual service test in both program representations.
For example, provision `q4-k-xl-dflash2` with `loom-fetch`, then run

```sh
bazel test --config=asan --config=amdgpu \
  --test_env=LOOM_MODEL_ASSETS=/path/to/provisioned/qwen4 \
  //model/Qwen/Qwen4-35B-A3B/test:serve_archive_q4_k_xl_dflash2_test
```

The name is `serve_<package>_test` for each [model package](../BUILD.bazel).
The [checker](serve_check.py) stages the built providers and the installation's
parameters and tokenizer. The test trusts the installation to match the model
lock. There are no checkpoint downloads during a test.

Two concurrent conversations look up different source symbols and consume
their own tool replies. A third request checks reasoning and the final answer.
Each conversation checks its own proposal and acceptance counts. The tests
also verify whether the server placed parameters in host memory. The elastic
device memory budget is 43 GiB for resident FP8 and 30 GiB for paged FP8 and
GGUF. The [SDK requirements](../README.md#serve-the-text-model) apply to
every preset, including resident models.
