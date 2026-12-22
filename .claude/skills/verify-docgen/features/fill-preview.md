# Preview docstrings

`docgen fill` without `--write` generates docstrings and prints them as a unified diff. It leaves every file alone.

## Sub-features

- `preview-diff` prints a diff per file.
- `preview-limit` stops after `--limit` generations.
- `preview-none` reports that there is nothing to do, without loading the model.

## How to get to it (user POV)

- Run `docgen fill <file or folder>`.
- Add `--limit <n>`.

## Driving it with drive.py

Preconditions: fresh fixtures for RUN and a cached model.

- **Diff.** `drive exec RUN preview -- fill sample.py` Exit 0. The diff adds a docstring with `Args:` and `Returns:` to `word_count` and to `add`. The last line is `dry run -- pass --write to apply`. No changed files.
- **Limit.** `drive exec RUN limit -- fill pkg --limit 1` Exit 0, with one docstring in the diff.
- **Nothing to do.** `drive exec RUN nothing -- fill documented.py` Exit 0, `nothing to do: no undocumented functions found`, and no `loading model...` line.

## Gotchas

- `Accumulator.__init__` in the sample is reported as `generated docstring failed validation`. That is the validator working, not a failure.
- `--limit` counts generations, including ones that then fail validation. Fewer docstrings than the limit is normal.
