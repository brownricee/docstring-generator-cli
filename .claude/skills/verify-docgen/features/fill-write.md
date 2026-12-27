# Write docstrings

`docgen fill --write` inserts the generated docstrings into the files and leaves everything else in them unchanged.

## Sub-features

- `write-file` updates one file.
- `write-dir` updates a folder, leaving skipped folders alone.
- `write-skip` names each function it will not fill, with the reason. A refusal that covers a whole file names the file.
- `write-crlf` keeps CRLF files CRLF.
- `write-encoding` writes in the encoding the file declares.
- `write-bom` keeps a UTF-8 byte order mark.
- `write-linked` keeps hard links, so every name of a file gets the change.
- `write-permissions` keeps a file's own Windows permissions.
- `write-long-path` writes a file whose path is just under the Windows length limit.
- `write-outdented` fills a method that has comments or string lines left of its indent, and keeps those lines.
- `write-edited` skips a file that changed while fill was running.
- `write-continues` skips a file that it cannot read, parse or write, and fills the files after it.

## How to get to it (user POV)

- Run `docgen fill <file or folder> --write`.

## Driving it with drive.py

Preconditions: fresh fixtures for RUN and a cached model.

- **File.** `drive exec RUN write -- fill sample.py --write` Exit 0, last line `wrote 2 docstring(s)`, and only `sample.py` changed.
- **Second view.** `drive exec RUN rescan -- scan sample.py` Lists only `Accumulator.__init__`: `1 of 4 functions missing docstrings`.
- **Folder.** `drive exec RUN write-dir -- fill pkg --write` Only `pkg/mod.py` changed. `pkg/.venv/vendored.py` did not.
- **Skip.** `drive exec RUN skip -- fill oneline.py --write` Exit 0, `skip oneline.py:1 one: one-line body`, no changed files.
- **Refused file.** `drive exec RUN refused -- fill formfeed.py --write` Exit 0, `skip formfeed.py: libcst could not reproduce the file exactly`, no changed files.
- **Bad file.** Make the fixture `latin1.py` read-only, then `drive exec RUN continues -- fill . --write` Exit 0, `skip broken.py: could not parse the file`, `skip latin1.py: could not write the file`, and `sample.py`, which comes after both, changed. Make `latin1.py` writable again before cleanup.
- **Declared encoding.** `drive exec RUN latin -- fill latin1.py --write` Then read `latin.files/latin1.py` as bytes. It has a docstring, the coding line, and `Caf\xe9` as one byte.
- **Byte order mark.** `drive exec RUN bom -- fill bom.py --write` Then read `bom.files/bom.py` as bytes. It has a docstring and starts with one `ef bb bf`.
- **Hard link.** Link first: `.venv/Scripts/python -c "import os,tempfile; d=os.path.join(tempfile.gettempdir(),'verify-docgen','RUN'); os.link(os.path.join(d,'sample.py'), os.path.join(d,'other.py'))"`. Then `drive exec RUN linked -- fill sample.py --write` Both `sample.py` and `other.py` are listed as changed, with the same hash in `linked.json`, and no `.docgen-*` file is left.
- **Outdented lines.** `drive exec RUN outdented -- fill outdented.py --write` Exit 0, `skip outdented.py:7 Report.render.tag: one-line body` and `wrote 1 docstring(s) to outdented.py`. In `outdented.files/outdented.py` the docstring is right under `def render`, and every other line is as it was.
- **Permissions.** Windows only, in PowerShell. Set `$f = "$env:TEMP\verify-docgen\RUN\sample.py"`, then `icacls $f /inheritance:r /grant:r "*S-1-1-0:F"`. Run `drive exec RUN permissions -- fill sample.py --write`, then `icacls $f`. The file has its docstrings, `Everyone:(F)` is still the only entry, and no `.docgen-*` file is left.
- **Long path.** Windows only, with `LongPathsEnabled` 0 in `HKLM\SYSTEM\CurrentControlSet\Control\FileSystem`. Otherwise the temporary file fits and this proves nothing. In PowerShell, set `$d = "$env:TEMP\verify-docgen\RUN"` and `$n = "a" * (251 - $d.Length) + ".py"`, then `Copy-Item "$d\pkg\mod.py" "$d\$n"`, which makes a path of 255 characters. `drive exec RUN long-path -- fill $n --write` Exit 0, `wrote 1 docstring(s)`, no `could not write the file`, and only that file changed.
- **CRLF.** `drive exec RUN write-crlf -- fill crlf.py --write` Then open `write-crlf.files/crlf.py` in the evidence folder as bytes. Every line must end in `\r\n`, and none in `\r\r\n`.
- **Edited mid-run.** With fresh fixtures, start `drive exec RUN edited -- fill sample.py --write` in the background and append a line to the fixture's `sample.py` about 1.5 s later, before generation ends (the whole run takes about 3 s). Exit 0, `skip sample.py: file changed while fill was running`, `wrote 0 docstring(s)`, and the file holds the appended line and no new docstring.

## Gotchas

- The `cannot be written in <encoding>` skip has no live recipe, because it needs the model to write a character the file cannot hold. `tests/test_cli.py` covers it with a stubbed model. Report it as not proven live.
- The in-place fallback, used when a new file cannot replace the old one, is driven here for hard links, permissions and long paths. `tests/test_scanner.py` covers a file open elsewhere and, on POSIX, a folder that refuses new files. A different owner and a mount point have no recipe and no test.
- Most editors hide `\r\r\n`. Count the bytes `0d 0d 0a`.
- `fill` reads every file first, then generates and writes one file at a time. An edit to a file that is not written yet causes a skip. An edit to a file already written is kept, along with its new docstrings, and causes no skip. Leave the fixtures alone unless you are proving `write-edited`.
- For the exhaustive check of what insertion may change, use the `verify-docstring-insertion` skill.
