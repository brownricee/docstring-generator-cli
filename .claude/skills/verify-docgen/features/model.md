# Choose or download the model

`docgen fill` downloads its model once, checks the download, and reuses it. `--model` uses a file of the user's own instead.

## Sub-features

- `model-download` fetches the model on first use, with progress.
- `model-cached` reuses the download.
- `model-path` loads the file given with `--model`.
- `model-bad-path` fails on a file that does not exist.

## How to get to it (user POV)

- Run `docgen fill` on a machine for the first time, on code with something to fill.
- Run `docgen fill <path> --model <file.gguf>`.

## Driving it with drive.py

Preconditions: fresh fixtures for RUN. `CACHED` is the model path that `drive doctor` prints.

- **Cached.** `drive exec RUN cached -- fill pkg` Prints `loading model...` and no `downloading model` line.
- **Own file.** `drive exec RUN own -- fill pkg --model CACHED` Exit 0 with a diff.
- **Bad path.** Use a target with a gap, because `fill` loads no model when there is nothing to do. `drive exec RUN bad-model -- fill pkg --model nope.gguf` Exit 1, stderr ends with `Model path does not exist: nope.gguf`, no changed files.
- **Download.** Only when the download code changed, because it moves 420 MB. Set `XDG_CACHE_HOME` to an empty folder for the command, then run `drive exec RUN download -- fill pkg`. Progress reaches 100% of the size, a diff follows, and the folder holds `docgen/docgen-0.5b-q5_k_m.gguf` with no `.part` file. Delete that folder afterward.

## Gotchas

- A bad `--model` path shows a full traceback, not a short error. That is how it behaves today.
- A crash with `0xc000001d` right after `loading model...` is the llama-cpp-python wheel, not docgen or the model. See the version limit in `pyproject.toml`.
