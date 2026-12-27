# docgen verification map

The maintained list of what a docgen user can do and how to prove each one. Read this first, then follow the feature file.

## Baseline preconditions

- `drive.py doctor` passes.
- `drive.py start RUN` made fresh fixtures. A `--write` changes them, so use a new RUN for the next recipe that needs the original files.

| Fixture | What it is for |
| --- | --- |
| `sample.py` | LF copy of `examples/sample.py`: 3 of 4 functions undocumented |
| `crlf.py` | the same file with CRLF line endings |
| `documented.py` | nothing to fill |
| `oneline.py` | `def one(): return 1`, which fill must refuse |
| `broken.py` | a syntax error, so the file is reported as a skip |
| `latin1.py` | declares `coding: latin-1` and holds a non-ASCII byte |
| `bom.py` | starts with a UTF-8 byte order mark |
| `formfeed.py` | libcst cannot reproduce it, so fill must refuse the file |
| `names.py` | a non-ASCII function name, for limited output encodings |
| `outdented.py` | a method with a comment and string lines left of its indent, and a nested function |
| `pkg/mod.py` | one undocumented function in a subfolder |
| `pkg/.venv/vendored.py` | must never be scanned or changed |

## Conventions

- `drive` below stands for `.venv/Scripts/python .claude/skills/verify-docgen/drive.py`, run from the repo root.
- Paths in output use the platform's separator, except in diff headers, which use `/` everywhere.
- Name the feature ID in what you report. If a path cannot be reached, give the command and the missing precondition. Do not count it as proven through another path.

## Features

- [Scan for gaps](./scan.md): list undocumented functions.
- [Preview docstrings](./fill-preview.md): `fill` without `--write`, including `--limit`.
- [Write docstrings](./fill-write.md): `fill --write`, skips, line endings, encodings and linked files.
- [Choose or download the model](./model.md): first-run download and `--model`.
- Version: `drive exec RUN version -- --version` Exit 0, prints the `version` in `pyproject.toml`, no changed files. It has no feature file.
