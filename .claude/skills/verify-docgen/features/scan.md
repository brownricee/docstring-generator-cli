# Scan for gaps

`docgen scan` lists each function without a docstring as `file:line  name`, then a total. It loads no model and changes nothing.

## Sub-features

- `scan-dir` scans a folder and its subfolders.
- `scan-file` scans one file.
- `scan-skip` leaves out virtualenvs, build output and files that do not parse.
- `scan-missing` rejects a path that does not exist.

## How to get to it (user POV)

- Run `docgen scan <folder>`.
- Run `docgen scan <file>`.

## Driving it with drive.py

Preconditions: fresh fixtures for RUN.

- **Folder.** `drive exec RUN scan -- scan .` Exit 0 in under about 2 s, last line `8 of 11 functions missing docstrings`, no changed files.
- **Skips.** In the same output, `vendored` and `broken.py` do not appear.
- **File.** `drive exec RUN scan-file -- scan sample.py` Lists `word_count` at line 22, `Accumulator.__init__` at 32 and `Accumulator.add` at 35, then `3 of 4 functions missing docstrings`.
- **Missing path.** `drive exec RUN scan-missing -- scan nope.py` Exit 2, and stderr says the path does not exist.

## Gotchas

- Scan never says that it ignored a file that does not parse. Only the count shows it.
- A folder on the skip list is still scanned when it is the path you name.
