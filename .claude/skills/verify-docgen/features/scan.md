# Scan for gaps

`docgen scan` lists each function without a docstring as `file:line  name`, then a total. It loads no model and changes nothing.

## Sub-features

- `scan-dir` scans a folder and its subfolders.
- `scan-file` scans one file.
- `scan-skip` leaves out virtualenvs, VCS folders and build output. It names each file that it cannot read, decode or parse, with the reason.
- `scan-encoding` reads a file in the encoding it declares, and prints a `\uXXXX` escape for a name that the output encoding cannot hold.
- `scan-missing` rejects a path that does not exist.

## How to get to it (user POV)

- Run `docgen scan <folder>`.
- Run `docgen scan <file>`.

## Driving it with drive.py

Preconditions: fresh fixtures for RUN.

- **Folder.** `drive exec RUN scan -- scan .` Exit 0 in under about 2 s, last line `12 of 15 functions missing docstrings`, no changed files.
- **Skips.** In the same output, `vendored` does not appear, and `skip broken.py: could not parse the file` does.
- **File.** `drive exec RUN scan-file -- scan sample.py` Lists `word_count` at line 22, `Accumulator.__init__` at 32 and `Accumulator.add` at 35, then `3 of 4 functions missing docstrings`.
- **Declared encoding.** In the folder output, `latin1.py:5  double` appears.
- **Byte order mark.** In the folder output, `bom.py:1  add` appears.
- **Limited output encoding.** `PYTHONIOENCODING=cp1252 drive exec RUN scan-cp1252 -- scan names.py` Exit 0 and `names.py:1  \u0444`, with no traceback. In PowerShell, set `$env:PYTHONIOENCODING` first and remove it after.
- **Missing path.** `drive exec RUN scan-missing -- scan nope.py` Exit 2, and stderr says the path does not exist.

## Gotchas

- The total leaves out the functions of a skipped file.
- `drive.py` forces UTF-8 output. Only `PYTHONIOENCODING` overrides it, so the normal recipes never reach the escapes.
- A folder on the skip list is still scanned when it is the path you name.
