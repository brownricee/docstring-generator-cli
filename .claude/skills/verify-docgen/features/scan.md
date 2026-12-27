# Scan for gaps

`docgen scan` lists each function without a docstring as `file:line  name`, then a total. The name includes the enclosing classes and functions. It loads no model and changes nothing.

## Sub-features

- `scan-dir` scans a folder and its subfolders.
- `scan-file` scans one file.
- `scan-skip` leaves out virtualenvs, VCS folders and build output. It names each file that it cannot read, decode or parse, and each folder that it cannot list, with the reason.
- `scan-encoding` reads a file in the encoding it declares, and prints an escape such as `\u0444` for a name that the output encoding cannot hold.
- `scan-missing` rejects a path that does not exist.
- `scan-check` exits 1 with `--check` if a function has no docstring or a file or folder was skipped. The listing and the total stay the same.

## How to get to it (user POV)

- Run `docgen scan <folder>`.
- Run `docgen scan <file>`.
- Add `--check` to either one, for example in CI.

## Driving it with drive.py

Preconditions: fresh fixtures for RUN.

- **Folder.** `drive exec RUN scan -- scan .` Exit 0 in under about 2 s, last line `14 of 17 functions missing docstrings`, no changed files.
- **Skips.** In the same output, `vendored` does not appear, and `skip broken.py: could not parse the file` does.
- **Nested names.** In the folder output, `outdented.py:2  Report.render` and `outdented.py:7  Report.render.tag` appear.
- **File.** `drive exec RUN scan-file -- scan sample.py` Lists `word_count` at line 22, `Accumulator.__init__` at 32 and `Accumulator.add` at 35, then `3 of 4 functions missing docstrings`.
- **Declared encoding.** In the folder output, `latin1.py:5  double` appears.
- **Byte order mark.** In the folder output, `bom.py:1  add` appears.
- **Limited output encoding.** `PYTHONIOENCODING=cp1252 drive exec RUN scan-cp1252 -- scan names.py` Exit 0 and `names.py:1  \u0444`, with no traceback. In PowerShell, set `$env:PYTHONIOENCODING` first and remove it after.
- **Missing path.** `drive exec RUN scan-missing -- scan nope.py` Exit 2, and stderr says the path does not exist.
- **Check, gaps.** `drive exec RUN check-gaps -- scan sample.py --check` Exit 1, the same stdout as `scan-file`, and an empty stderr.
- **Check, clean.** `drive exec RUN check-clean -- scan documented.py --check` Exit 0, last line `0 of 1 functions missing docstrings`, and an empty stderr.
- **Check, broken file.** `drive exec RUN check-broken -- scan broken.py --check` Exit 1, stdout has the skip line and `0 of 0 functions missing docstrings`, and stderr says `1 path could not be checked`.

## Gotchas

- The total leaves out the functions of a skipped file, so `--check` can exit 1 after a total of `0 of 3`. Stderr then says how many paths could not be checked.
- `drive.py` forces UTF-8 output. Only `PYTHONIOENCODING` overrides it, so the normal recipes never reach the escapes.
- A symbolic link to a folder is not followed or reported, so `--check` can pass with gaps behind it. Windows junctions are followed.
- A folder on the skip list is still scanned when it is the path you name.
