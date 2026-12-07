# Author or adapt a model

Start with a package that implements the service you want to provide. Its
developer README points to the entry points, build targets, and tests. You can
work in a fork or publish a model independently. [Model packages](../model/README.md) · [Development setup](development.md#select-a-compiler)

## Find the owning file

Each base model lives under `model/<original-publisher>/<base-model>/`.
Compatible checkpoints and quantizations are variants of the same model.

| To change | Start with |
| --- | --- |
| Services, supported assets, or presets | `model.json`. The adjacent `model.json.lock` pins the assets. |
| Model-specific preparation or execution | `program/`. Its adjacent tests and the package's `test/` directory exercise that code. |
| Which programs ship | The package's `BUILD.bazel`. |
| Instructions for users | `OVERVIEW.md`, which introduces the model and shows a real request. |
| Where developers should look | `README.md`, which links to the implementation and its checks. |

The SDK defines the card format and service callbacks. The component guide
covers where reusable code belongs. [Model cards](https://rocm.github.io/hrx-system/loom/serving/model-documents/#portable-model-cards) · [Service programs](https://rocm.github.io/hrx-system/loom/serving/model-programs/) · [Component authoring](component-authoring.md)

## Derive compiler files from provider dependencies

In `BUILD.bazel`, `loom_model` names the entry programs and the libraries
available for runtime selection. Each provider declares its direct
dependencies. Bazel uses the same graph to package the original sources or
relocatable bytecode. After changing that graph, refresh the card from the
repository root and review the diff.

```sh
python dev.py model-card --fix
```

The generated file lists use repository-relative paths. The program-set origin
tells fetch where to find that tree relative to the published card.
`python dev.py model-card --check` verifies the lists. [Bazel rules](../build_tools/bazel/README.md)

## Exercise the model

Run the package's focused checks while editing. Then build the programs you
intend to ship and exercise the service with the locked checkpoint. Compare
its output with an independent reference. For a streaming service, include a
request that crosses a chunk boundary. The package README gives the commands
and required assets. [Build and test](development.md#build-and-check)

## Document and publish

Generate the model reference from `OVERVIEW.md` and the card. Refresh the
asset lock when checkpoint or tokenizer files change. Publish the card, its
lock, and the program files at their declared locations, along with the
applicable licenses. A user can pass the card URL to `loom-fetch` and serve
the installed card with `loom-serve`. Catalog inclusion is optional.
[Generated references](https://github.com/ROCm/hrx-system/tree/main/loom/py/loom/model#generated-references) · [Acquisition and locks](https://github.com/ROCm/hrx-system/tree/main/loom/py/loom/model#acquisition) · [Official catalog contributions](../CONTRIBUTING.md#scope)
