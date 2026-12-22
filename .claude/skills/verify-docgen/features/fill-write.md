# Write docstrings

`docgen fill --write` inserts the generated docstrings into the files and leaves everything else in them unchanged.

## Sub-features

- `write-file` updates one file.
- `write-dir` updates a folder, leaving skipped folders alone.
- `write-skip` names each function it will not fill, with the reason.
- `write-crlf` keeps CRLF files CRLF.
- `write-edited` skips a file that changed while fill was running.

## How to get to it (user POV)

- Run `docgen fill <file or folder> --write`.

## Driving it with drive.py

Preconditions: fresh fixtures for RUN and a cached model.

- **File.** `drive exec RUN write -- fill sample.py --write` Exit 0, last line `wrote 2 docstring(s)`, and only `sample.py` changed.
- **Second view.** `drive exec RUN rescan -- scan sample.py` Lists only `Accumulator.__init__`: `1 of 4 functions missing docstrings`.
- **Folder.** `drive exec RUN write-dir -- fill pkg --write` Only `pkg/mod.py` changed. `pkg/.venv/vendored.py` did not.
- **Skip.** `drive exec RUN skip -- fill oneline.py --write` Exit 0, `skip oneline.py:1 one: one-line body`, no changed files.
- **CRLF.** `drive exec RUN write-crlf -- fill crlf.py --write` Then open `write-crlf.files/crlf.py` in the evidence folder as bytes. Every line must end in `\r\n`, and none in `\r\r\n`.
- **Edited mid-run.** With fresh fixtures, start `drive exec RUN edited -- fill sample.py --write` in the background and append a line to the fixture's `sample.py` about 2.5 s later, before generation ends. Exit 0, `skip sample.py: file changed while fill was running`, `wrote 0 docstring(s)`, and the file holds the appended line and no new docstring.

## Gotchas

- Most editors hide `\r\r\n`. Count the bytes `0d 0d 0a`.
- `fill` reads every file before it generates anything, so an edit to any target during the run causes a skip. Leave the fixtures alone unless you are proving `write-edited`.
- For the exhaustive check of what insertion may change, use the `verify-docstring-insertion` skill.
