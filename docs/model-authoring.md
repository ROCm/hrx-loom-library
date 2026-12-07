# Author or adapt a model

A Loom model is a portable card plus the programs that implement its services.
The card connects those programs to exact compatible checkpoints, tokenizers,
and named presets. The library provides examples and reusable components;
publication does not require admission to the official catalog.

## Start from a fork

Fork this repository and clone your fork. From its root, select your installed
Loom SDK and build the small Moonshine package as a concrete starting point:

```sh
python dev.py setup --sdk
bazelisk build //model/moonshine-ai/moonshine-streaming-tiny:source //model/moonshine-ai/moonshine-streaming-tiny:archive
```

The [development setup](development.md#select-a-compiler) lists prerequisites
and shows how to select a local HRX checkout. That selection keeps compiler and
model edits in one build graph: there is no wheel reinstall or compiler-copy
step between edits and the next model build.

Bazel produces the selected card and its program files. It does not fetch model
weights or put them into the build cache. The [Moonshine development guide](../model/moonshine-ai/moonshine-streaming-tiny/README.md)
shows how to install each built representation and run its native service
checks. Use the corresponding guide for the model you are adapting.

## Put each fact in its owning file

Start from the package closest to your service and architecture, keeping its
reusable dependencies explicit. A model package has these responsibilities:

| File or directory | Responsibility |
| --- | --- |
| `model.json` | Model identity, program providers, supported asset variants, service versions, and presets. |
| `model.json.lock` | Exact asset identities; program files are versioned with the source checkout. |
| `OVERVIEW.md` | Standalone user instructions, upstream links, supported behavior, and licenses. |
| `README.md` | Developer entry point for composition, builds, and independent tests. |
| `BUILD.bazel` | Program libraries, model packages, and generated documentation. |
| `program/` | Model-specific preparation, orchestration, and device implementations. |
| `test/` | Small numerical/state cases and checks against independent model outputs. |
| `LICENSE.*` | License texts for the third-party material the package uses. |

A separate `serve.json` is useful for a deployment's aliases, placement, or
execution overrides. Users can also serve a fetched card directly; serving
configuration is not part of the model's identity.

For a new base model, use `model/<original-publisher>/<base-model>/`, matching
its original Hugging Face organization and name where available. Keep derived
quantizations under the original base model as variants. Changing a checkpoint
format is not enough to make it supported: the parameter loader and programs
must agree on its tensor names, shapes, and representation.

A card's parameter keys name scopes used by the programs. Multiple checkpoint
files can populate the same scope in order. Tokenizers and voice recordings
have explicit roles; they are not inferred from arbitrary filenames. Origins
name reusable acquisition locations, and each file can specify a different
remote name and local destination. Shared programs use card-relative origins,
such as `../../../program/text/qwen3_8/chat.loom`, so a checkout, fork, or
published snapshot supplies the entire implementation. Checkpoint origins
retain their independent upstream identities.

Program sets describe linker inputs and libraries. Source and bytecode
sets can implement the same service; bytecode still supports linking and
runtime specialization. JIT `config` values select program behavior, while
presets record canonical execution choices. Device placement and request-time
adapters remain deployment or request choices.

The [model-card reference](https://rocm.github.io/hrx-system/loom/serving/model-documents/#portable-model-cards)
and its [JSON schema](https://github.com/ROCm/hrx-system/blob/main/loom/py/loom/model/model-card.v1.schema.json)
own the complete format. Keep the card's schema and service versions explicit.
The [service-program guide](https://rocm.github.io/hrx-system/loom/serving/model-programs/)
defines the callbacks the programs implement.

## Reuse and check the implementation

Keep architecture-specific parameter interpretation and orchestration in the
model. Shared service policy belongs in `program/`, concrete launch contracts
in `kernel/`, and reusable representations and algorithms in `motif/`.
[Repository layers](development.md#repository-layers) explains these boundaries.
The [component-authoring guide](component-authoring.md) shows production and
test declarations, provider dependencies, and the local check commands.

Model programs use `loom_library` from `//build_tools/bazel:defs.bzl`.
A `loom_model` target selects a card preset and its compiler composition.
External weights, tokenizers, and recordings retain their acquisition
descriptors. Small fixtures and swatches can be declared build inputs.

### Derive compiler files from provider dependencies

The [Qwen composition](../model/Qwen/Qwen3.8-27B/BUILD.bazel) declares primary
`inputs` and independently selected `libraries` as Loom provider targets.
For its text service, those roots are:

```python
inputs = [
    "//model/Qwen/Qwen3.8-27B/program:prepare",
    "//program/text/qwen3_8:chat",
    "//model/Qwen/Qwen3.8-27B/program:identity",
],
libraries = [
    "//model/Qwen/Qwen3.8-27B/program:commands",
    "//program/text/qwen3_8:epoch",
    "//program/text/qwen3_8:vision_pixels",
    "//program/text/qwen3_8:vision_stages",
],
```

Each provider owns its direct `deps`, original `srcs`, importer settings, and
auxiliary `data`. Analysis carries their transitive closure into the package
and the card. A shared template's new motif dependency therefore reaches every
managed consumer without another flattened list in a model BUILD file.
Runtime-selected stages still need declared dependencies: analysis cannot infer
provider names constructed by a running preparation program. Production
providers exclude check programs and independent test oracles; those belong
to separate `loom_test` inputs.

`form` selects `sources` or `module` for the complete provider closure.
Sources are the original declared files, which may themselves be bytecode;
module selects each provider's merged relocatable output. The program-set key
has no format semantics. Qwen offers source and archive packages. An archive
contains per-provider bytecode modules that are linked and specialized at
runtime. Its `prepare` provider retains the auxiliary weight policies in both
forms.

Refresh the checked-in compiler lists after changing the graph:

```sh
python dev.py model-card --check
python dev.py model-card --fix
```

`--check` prints a unified diff and fails when the card differs. `--fix` writes
that diff; running it again leaves the file untouched.
`--target=//model/Qwen/Qwen3.8-27B:all` restricts the query and can be repeated.
Both modes use
Bazel analysis, without running the compiler, downloading weights, or building
the listed bytecode. The normal authoring test command and commit hook check
managed cards. Hook checks require complete staged build/card changes and a
matching file inventory, so they cannot validate an unstaged glob addition.

Synchronization writes `inputs`, `libraries`, and their compiler annotations.
Authors control explicit origins, per-file acquisition locations, model facts,
services, variants, presets, execution configuration, and asset locks. Several
preset targets may name one program set only when they describe the same
compiler closure. Explicit `files`/`data` mappings remain available for
compositions whose cards are maintained by hand.

Generated paths are relative to the repository root. For a nested card,
synchronization supplies the relative path back to that root when a managed
program set has no explicit origin. For example, the Qwen embedding card at
`model/Qwen/Qwen3-Embedding-0.6B/model.json` gets `"origin": "../../../"`
and acquires providers from the same published snapshot.
Fetch places `model.json` at the installation root and preserves the selected
repository-relative tree beneath it. The authored
`directory` follows that layout, such as `model/Qwen/Qwen3.8-27B/program`.
Runtime paths remain relative to the installed card; serving does not discover
a Git root. A bytecode publication must provide its generated modules at the
declared origin; synchronization does not publish them.

Provider-derived composition currently requires providers in the same Bazel
repository and literal importer options. A source importer using
`$(location ...)` options cannot yet be projected to a portable card and fails
analysis. The explicit mapping form can still describe such a composition.

### Exercise the model

Run the small program and numerical tests during iteration:

```sh
bazelisk test --config=asan --config=amdgpu //model/moonshine-ai/moonshine-streaming-tiny/program/... //model/moonshine-ai/moonshine-streaming-tiny/test/...
```

Full-model checks use a separately provisioned installation and the **current
built programs**, with independent inputs and expected outputs. Follow the
model's developer README to select those checks and provide its assets. The
card, lock, programs, and test inputs determine cache identity; full checkpoint
bytes stay outside Bazel. Tests trust the provisioned assets to match the lock,
while `loom-fetch` owns acquisition verification.

Checked-in locks use version 2 with `"scope": "assets"`. Editing a program or
adding a provider needs no checksum update or `--no-lock`: Git versions the
source, and Bazel tracks its declared inputs. Shared providers follow the same
checkout or publication as the model card, without per-model library pins or
origin overrides.
The repository authoring check rejects complete locks alongside model cards.

Fetch copies programs and auxiliary files by default while sharing asset
storage. An edit therefore affects only that installation, and repeating fetch
preserves it. `--materialize=share` explicitly shares every file;
`--materialize=copy` also copies weights and other assets.

Named origin overrides can reuse local assets. `--no-lock` permits experiments
with different asset bytes, while `--offline` requires local or cached inputs. The
[fetch guide](https://rocm.github.io/hrx-system/loom/serving/workflows/fetch-and-serve/#reuse-local-assets-and-configure-a-deployment)
explains these controls. The [live-development guide](https://rocm.github.io/hrx-system/loom/serving/workflows/live-model-development/)
covers compatible program replacement on a running server.

### Qualify streaming speech

Start with a reference for the model's numerics. For a codec decoder, feed
the same acoustic codes or latents to the reference and the Loom provider.
Compare the waveform for the whole input and when a chunk boundary splits
it. This isolates filter history and end-of-stream handling from sampling.

At the final decoder store, the audio motif packs each normalized sample and
records whether it is finite. The service checks the requested prefix before
publishing the packed samples. Exercise a full tile, a partial tile, and the
model's first and final blocks. Pocket's streaming-state checks
run the same decoder operations on a single native CPU worker and on GPU
workgroups. [Streaming PCM16](../motif/audio/README.md#streaming-pcm16)

For pitch-preserving playback, Fish passes a 44.1 kHz row with no prefix.
Pocket passes a 24 kHz row with its four-byte decoder score ahead of the
samples. Both use the same playback stage. The decoder supplies the live
sample count and the final-block flag. Playback owns the sample clock,
overlap history, and the final drain. [Streaming playback](../program/audio/README.md)

The `speech_model_test` rule runs a checker against a built source or bytecode
card and the checkpoint supplied in `LOOM_MODEL_ASSETS`. Model checkers use
`loom_serve_testing.speech_check` for real server lifetimes, cohort replay,
cancellation, and verifying every streamed PCM block. Fish uses the optional
take callback to replay a dialogue after restart. Each model supplies its
voice inputs, independent reference, and expected audio geometry.

For timing, render seeded lines through the installed service, first alone and then
while other speakers join, leave, or change rows. With Pocket running on
port 8080, a four-variant audition measures first audio and compares each
variant's PCM with its isolated render.

```sh
bazelisk run @hrx//loom/src/loom/serve/testing/loom_serve_testing:speech_benchmark -- \
  --server=http://127.0.0.1:8080 --model=kyutai/pocket-tts --voice=alba \
  --scenario=audition --verify-solo
```

To exercise a model's text-chunk counter, send enough text to cross a chunk
boundary **in one request**. Compare its first render with a warm voice and
with a run under `--pool_backing=fixed`, where the provider rebuilds its
prefix. The `reader` and `seek` scenarios send paragraphs as separate
requests and measure gaps at the playback cursor. For a model that exports
portable takes, `--return-take` also compares the performance codes. A
separate continuation can then use the saved take after a server restart.
[Pocket package checks](../model/kyutai/pocket-tts/test/README.md) ·
[Fish voice and dialogue requests](../model/fishaudio/drama-3/OVERVIEW.md)

## Document and publish

Write `OVERVIEW.md` so it works without the surrounding repository: introduce
the model, link its upstream sources, state supported inputs and hardware,
and show acquisition followed by a real request. Use absolute publication
links in this overview. The generated reference appends variant and preset
settings, exact asset URLs, scopes, and destination paths from the card:

```sh
bazelisk build //model/moonshine-ai/moonshine-streaming-tiny:reference
```

The output is
`bazel-bin/model/moonshine-ai/moonshine-streaming-tiny/reference.md`. The action
reads the card, overview, and optional lock, without downloading weights.
Outside Bazel, the SDK provides the same generator:

```sh
python -m loom.model.documentation --card model.json --overview OVERVIEW.md --card-url https://example.org/my-model/model.json --output reference.md
```

After changing assets, refresh the authored lock with
`loom-fetch model.json --update-lock --all-variants` to cover every compatible
choice, or select one variant for an exact subset. This all-variants update
reads only assets; it does not require source files or generated bytecode to be
present. Lock updates and asset acquisition run outside Bazel. Keep development
output and locks outside `bazel-bin`, as the
[Moonshine package guide](../model/moonshine-ai/moonshine-streaming-tiny/README.md#install-built-providers)
demonstrates.

An immutable publication can additionally seal every program and auxiliary
file with `--update-lock --lock-scope=all`. Generate that complete lock beside
the published artifacts rather than checking it into the source tree. Its
program commitments apply to those output bytes and must be regenerated when
the representation changes. The [acquisition reference](https://github.com/ROCm/hrx-system/tree/main/loom/py/loom/model#acquisition)
defines both scopes and their version compatibility.

Publish the card, its adjacent lock, and referenced program files at locations
reachable through their declared paths and origins. Retain the source and
checkpoint licenses. A GitHub repository, a Hugging Face repository, or another
HTTPS host can supply those files; users pass the raw `model.json` URL to
`loom-fetch`, then the installed card to `loom-serve`.

An independent model repository can use the SDK format and
[public HRX build rules](https://rocm.github.io/hrx-system/loom/workflows/build-with-bazel/#depend-on-hrx)
without this repository's layout or policy wrappers. Reusable library providers
can be dependencies instead of copied implementations. Neither a fork nor an
independent model needs an entry in the official `catalog.json`.

For a proposed official addition, follow the [contribution scope](../CONTRIBUTING.md#scope)
before doing a large port. The official catalog is generated from its selected model cards
with `python -m loom.model.catalog`; `//build_tools/bazel:catalog_test` checks it
against those cards without reading weights. Its checked-in BUILD declaration
is the authoritative list, not a second inventory in this guide.
