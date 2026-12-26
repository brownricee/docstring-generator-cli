# Preview docstrings

`docgen fill` without `--write` generates docstrings and prints them as a unified diff. It leaves every file alone.

## Sub-features

- `preview-diff` prints a diff for each file that got a docstring.
- `preview-limit` stops after `--limit` generations.
- `preview-none` reports that there is nothing to do, without loading the model.

## How to get to it (user POV)

- Run `docgen fill <file or folder>`.
- Add `--limit <n>`.

## Driving it with drive.py

Preconditions: fresh fixtures for RUN and a cached model.

- **Diff.** `drive exec RUN preview -- fill sample.py` Exit 0. The diff adds a docstring with `Args:` and `Returns:` to `word_count` and to `add`. The last line is `dry run -- pass --write to apply`. No changed files.
- **Apply.** In a new folder outside any git repo, put a file whose function has a form feed line in its body. Run `docgen fill . > p.diff` there, in `cmd` or a POSIX shell, then `git apply -p0 p.diff`. Exit 0, and the file has the docstring.
- **Apply from elsewhere.** Repeat with `docgen fill ../f.py > p.diff` from a subfolder. stderr names the folder to run `git apply -p0` in. Run it there. Exit 0, and the file has the docstring. With an absolute path to a file under the current folder, stderr has no such line and the diff applies in place.
- **Limit.** `drive exec RUN limit -- fill sample.py --limit 1` Exit 0. The diff adds a docstring to `word_count` and none to `add`.
- **Nothing to do.** `drive exec RUN nothing -- fill documented.py` Exit 0, `nothing to do: no undocumented functions found`, and no `loading model...` line.

## Gotchas

- `Accumulator.__init__` in the sample takes no arguments and returns nothing, so the model tends to invent a section for it. `fill` stops there and keeps the text before it. A `generated docstring failed validation` line for it is also correct: the model repeated itself.
- `--limit` counts generations, including ones that then fail validation. Fewer docstrings than the limit is normal.
- A preview prints the same skips as [Write docstrings](./fill-write.md), except `file changed while fill was running` and `could not write the file`.
