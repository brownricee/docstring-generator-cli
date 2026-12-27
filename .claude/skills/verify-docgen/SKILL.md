---
name: verify-docgen
description: Drive the real docgen command line (scan, fill, fill --write) on disposable files with the real model, and keep evidence. Use to prove a change to the docgen CLI works the way a user would see it, or to reproduce a CLI bug.
---

# Verify docgen

docgen is a short-lived CLI. There is no server: install it once, then run each command on fixtures. `drive.py` in this folder does the driving. It runs the installed `docgen` executable, records output, exit code and which files changed, and never touches the checkout's own sources.

Commands below use Windows paths from the repo root. On POSIX use `.venv/bin/python`.

## Launch

```bash
python -m venv .venv
.venv/Scripts/python -m pip install -e ".[dev,fill]" --extra-index-url https://abetlen.github.io/llama-cpp-python/whl/cpu
```

Python 3.10 or later. `.venv/` is gitignored. `pyproject.toml` limits llama-cpp-python to versions whose Windows wheel runs on a CPU without AVX-512. Others die there with `0xc000001d` (illegal instruction).

The first `fill` downloads a 420 MB model to the user's cache (`%LOCALAPPDATA%\docgen`, `$XDG_CACHE_HOME/docgen` or `~/.cache/docgen`). Later runs reuse it. Ready means `doctor` passes.

## Doctor

```bash
.venv/Scripts/python .claude/skills/verify-docgen/drive.py doctor
```

Read-only. It checks that the `docgen` command exists, that it imports from this checkout, that llama-cpp-python starts on this CPU, and whether the model is cached. Run it first whenever something looks off.

## Drive

Pick a RUN name not used before, then:

```bash
.venv/Scripts/python .claude/skills/verify-docgen/drive.py start RUN
.venv/Scripts/python .claude/skills/verify-docgen/drive.py exec RUN scan -- scan .
.venv/Scripts/python .claude/skills/verify-docgen/drive.py exec RUN preview -- fill sample.py
.venv/Scripts/python .claude/skills/verify-docgen/drive.py exec RUN write -- fill sample.py --write
```

Everything after `--` goes to `docgen` unchanged, with the fixtures as working directory. `exec` returns docgen's exit code. The feature recipes are in [features/](features/README.md).

RUN names keep runs apart, so two can go side by side. Each `fill` needs about 0.6 GB of RAM. Do not start two while the model is still downloading: both write the same `.part` file.

## Evidence

`exec` writes to `build/verify-docgen/RUN/` (gitignored):

- `LABEL.stdout.txt` and `LABEL.stderr.txt`
- `LABEL.json`: command, exit code, seconds, changed files, and file hashes before and after
- `LABEL.files/`: a copy of each file the command changed. On Windows, a copy whose path would be too long is named by its hash in `LABEL.json`

Proof standards:

- Use the real command and the real model. The stubbed model in `tests/` proves other things.
- For a write, show the changed file and a second `scan` that no longer lists the function.
- For a dry run, `changed_files` must be empty. The "dry run" message alone proves nothing.
- Judge the exit code together with the output. A skip still exits 0, except in `scan --check`.
- Do not assert exact docstring wording. Assert that the docstring is there, with the right sections.

## Cleanup

```bash
.venv/Scripts/python .claude/skills/verify-docgen/drive.py cleanup RUN
```

Deletes only that run's fixtures in the temp folder. Evidence and the cached model stay.
