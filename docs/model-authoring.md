# Author or adapt a model

Start with a [model package](../model/README.md) that implements the service
you want to provide. Its developer README points to the entry points, build
targets, and tests. You can work in a fork or publish independently.

## Start from a fork

Select an installed SDK or an [HRX source checkout](development.md#select-a-compiler).
For a small example, build Moonshine in both representations at the library
root. It needs no learned weights during the build.

```sh
python dev.py setup --sdk
bazelisk build //model/moonshine-ai/moonshine-streaming-tiny:source //model/moonshine-ai/moonshine-streaming-tiny:archive
```

Follow the [Moonshine installation guide](../model/moonshine-ai/moonshine-streaming-tiny/README.md#install-built-providers)
to fetch its pinned assets, install the generated programs, and exercise the
service.

## Find the owning file

Each base model lives under `model/<original-publisher>/<base-model>/`.
Compatible checkpoints and quantizations are variants of the same model.
Parameter names, shapes, and encodings must agree with the model's programs.

| To change | Start with |
| --- | --- |
| Services, supported assets, or presets | `model.json`. The adjacent `model.json.lock` pins the assets. |
| Model-specific preparation or execution | `program/`, its adjacent tests, and the package's `test/` directory. |
| Which programs ship | The package's `BUILD.bazel`. |
| Instructions for users | `OVERVIEW.md`, which introduces the model and shows a real request. |
| Where developers should look | `README.md`, which links to the implementation and its checks. |

The SDK defines the [card format](https://rocm.github.io/hrx-system/loom/serving/model-documents/#portable-model-cards)
and the [service callbacks](https://rocm.github.io/hrx-system/loom/serving/model-programs/).
The [component guide](component-authoring.md) covers reusable code.

## Derive compiler files from provider dependencies

In `BUILD.bazel`, `loom_model` names entry programs as `inputs` and the
`libraries` available for runtime selection. Declare the providers even
when a stage's name is constructed at run time. See the
[Qwen composition](../model/Qwen/Qwen3.8-27B/BUILD.bazel) and the
[Bazel rules](../build_tools/bazel/README.md).

Each provider declares its sources, importer settings, auxiliary data,
and direct dependencies. With `form="sources"`, Bazel packages the original
files. With `form="module"`, it packages relocatable bytecode for each
provider. Both forms support runtime linking and specialization.

After changing that graph, refresh the card from the library root and
review the diff.

```sh
python dev.py model-card --fix
python dev.py model-card --check
```

Add `--target=//model/Qwen/Qwen3.8-27B:all` to limit the query. These
commands use Bazel analysis without downloading weights or building the
bytecode. Stage the complete build inputs, added or removed files, and
updated cards together. The commit hook checks the staged inputs against
the filesystem used for that analysis.

The generated lists use repository-relative paths. A card three directories
below the library root can set the program set's `origin` to `../../../`.
Fetch puts the selected card at the installation root and preserves the
program paths beneath it. The program set's `directory` names the model's
program directory in that tree. Asset origins, service versions, variants,
presets, and settings remain authored.

Provider-derived composition requires providers in the same repository
and literal importer options. Use explicit `files` and `data` mappings
when an importer needs a Bazel expansion such as `$(location ...)`.

## Preserve special tokens in chat output

Check the publisher's tokenizer before choosing how to split reasoning,
answers, and tool calls. Qwen3.8's `<think>` and `</think>` are ordinary
text. Its [chat tests](../program/text/qwen3_8/test/chat_test.loom) use
the shorter output callbacks, which skip special tokens.

When a boundary is a special token, keep the tokenizer and extend both
callbacks together. A v2 text service exports this pair.

```text
text_output_next_v2(response: buffer, cursor: i64, state: i64, phase: i32, controls: buffer) -> (i64, i64, i64, i64)
text_parse_tools_v2(schemas: buffer, suffix: buffer, controls: buffer, truncated: i64, suffix_origin: i64) -> buffer
```

Each row of `controls` gives the start byte, exclusive end byte, and token
ID as three little-endian `i64` values. Both offsets are absolute in
`response`. A reserved token with ID 128 and eight bytes of spelling after
three bytes of text produces the row `(3, 11, 128)`. Ordinary tokens
spelling the same text produce no row. Test both with generated token IDs.

The service consumes the terminal token and drops rows as the cursor
advances. Leave the cursor at the start of a tool call so the tool parser
receives the whole frame. Subtract `suffix_origin` from a byte offset
to index `suffix`. Rebuild packaged bytecode after changing the exports.

## Exercise the model

Run the [focused checks](development.md#build-and-check) while editing.
Then build the programs you intend to ship and exercise the service with
the pinned checkpoint. Compare the result with an independent reference.
For streaming, include a request crossing a chunk boundary. The package
README gives the commands and required assets.

Installed-service checks trust the provisioned assets to match the lock.
`loom-fetch` verifies their identity. When testing different asset bytes,
update the lock so that the test cache also sees the change.
The [fetch guide](https://rocm.github.io/hrx-system/loom/serving/workflows/fetch-and-serve/#reuse-local-assets-and-configure-a-deployment)
covers origin overrides, offline acquisition, and materialization modes.

## Document and publish

Write `OVERVIEW.md` for readers without a checkout. Use absolute upstream
links and include the hardware requirements, licenses, and a complete
fetch-to-request example. The generated reference combines this guide
with exact asset identities, options, and presets from the card.

```sh
bazelisk build //model/moonshine-ai/moonshine-streaming-tiny:reference
```

The [SDK reference generator](https://github.com/ROCm/hrx-system/tree/main/loom/py/loom/model#generated-references)
also works outside Bazel.

```sh
python -m loom.model.documentation --card model.json --overview OVERVIEW.md --card-url https://example.org/my-model/model.json --output reference.md
```

The authored version 2 lock covers external assets. Refresh it after
changing checkpoints, tokenizers, or voice recordings.

```sh
loom-fetch model.json --update-lock --all-variants
```

Program edits leave that lock untouched. For an immutable release, use
`--update-lock --lock-scope=all` to include generated program bytes.
Keep complete locks with the published files and outside the source
tree. See [acquisition and locks](https://github.com/ROCm/hrx-system/tree/main/loom/py/loom/model#acquisition).

Publish the card, its lock, the program files at their declared locations,
and the applicable licenses. Users can pass the card URL to `loom-fetch`
and the installed card to `loom-serve`. Independent model repositories
can use the [public HRX build rules](https://rocm.github.io/hrx-system/loom/workflows/build-with-bazel/#depend-on-hrx).

Catalog inclusion is optional. For an [official addition](../CONTRIBUTING.md#scope),
update the card list in the [catalog test](../build_tools/bazel/BUILD.bazel)
and the [model index](../model/README.md). Regenerate `catalog.json` from
those cards with `python -m loom.model.catalog` and run
`//build_tools/bazel:catalog_test` to compare it with the authored cards.
