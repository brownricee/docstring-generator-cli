---
name: verify-docstring-insertion
description: Exhaustively check, within stated bounds, that `docgen fill --write` adds the generated docstring to the right function and changes nothing else in the user's file. Use before and after any change to docgen/inserter.py, docgen/scanner.py, the `fill` command in docgen/cli.py, postprocess or is_usable in docgen/generator.py, or scan_source in docgen/astutils.py.
---

# Verify docstring insertion

**Property:** after `docgen fill --write`, each file is the original file plus docstrings, and each docstring says what the model wrote about that function.

**Harm if it breaks:** the tool corrupts or misdocuments source code that belongs to someone else.

No formal verifier runs on this code: it is Python on top of libcst's native parser. So `check.py` runs the real functions, not a model of them, on every case inside a bound. A pass covers that bound. It is not a proof for all inputs.

## Run it

From the repo root (POSIX: `.venv/bin/python`):

```bash
python -m venv .venv                                   # once
.venv/Scripts/python -m pip install typer libcst       # once
.venv/Scripts/python -m pip install -e . --no-deps     # once
.venv/Scripts/python .claude/skills/verify-docstring-insertion/check.py            # about 60 s
.venv/Scripts/python .claude/skills/verify-docstring-insertion/check.py --mutants  # about 30 s
```

No model is needed. The first output line names the `docgen` it checked. To check a scratch copy, put the folder that holds its `docgen/` in `PYTHONPATH` and confirm that line.

| Exit | Meaning |
| --- | --- |
| 0 | Every rule holds. This is the state at the sync commit. |
| 2 | Only findings listed in `KNOWN` in `check.py`. There are none now. |
| 1 | A `NEW BREAK`, or with `--mutants` a broken variant that was not caught. |

Run `--mutants` after you edit `check.py` or the covered code. It breaks the code 23 ways in memory and requires the check to notice each one.

## Rules

- `valid`: the written bytes parse as Python, with type comments on.
- `only-docstrings-added`: deleting the inserted lines gives back the original file, byte for byte.
- `says-what-was-generated`: the docstring Python reads back is the text that passed `is_usable`. Line-ending style and whitespace on blank lines are ignored.
- `right-function`: the docstring was generated from the function it sits in.
- `layout`: inserted lines use the newline of the function they are in and the block's indent.
- `placement`: the line right above a docstring is the end of the `def` line or the function's type comment. Other comments, blank lines and `# type: ignore` stay below the docstring, unless they were above the type comment.
- `not-dropped`: no function under `MAX_CODE_CHARS` with a body on its own lines is skipped, unless the file's encoding cannot hold its docstring.
- `no-crash`: `fill` finishes.

## Bounds

- **Generated text:** every string of up to 6 characters over `"`, `'`, `\`, newline, space, tab, `a` and carriage return, plus every non-surrogate character U+0000 to U+FFFF once as `a?b`. Each goes through `postprocess`, `is_usable` and `insert_docstrings`, in LF and CRLF files.
- **Function shapes:** every combination of newline (LF, CRLF, or a mix that gives every body and every text both kinds of function), indent, enclosing block, decorator, `def`/`async def`, signature layout and first body statement, with the prefixes in `PLACEMENTS`. Each file goes through the real `fill` on disk. A stub replaces the model and names the function it was shown.

**Not covered:** the model and the quality of its text, section matching against signatures, functions with parameters, `--limit`, mixed line endings inside one function, files that change while `fill` runs (`tests/test_cli.py` tests the skip), and interrupted writes.

## Reading a NEW BREAK

The report gives the rule and the smallest case. To see it, call `build(case)` or `check_shapes([case])` for a shape case, or `insert_docstrings("def f():\n    pass\n", {1: text})` for a text case, from a Python started in this folder.

It is a real bug if the user's file on disk would show the problem. It is a modeling error if the case breaks a documented limit (one-line bodies, `MAX_CODE_CHARS`) or the change alters behavior on purpose. Then correct the rule or `build`, say why in the commit, and run `--mutants`. Never add to `KNOWN` just to get exit 2: an entry needs a cause you can point to and the user's agreement to leave it.

`mutant ...: its target code is gone` means a refactor moved the code that a variant edits. Point the variant at the new code. Do not delete it.

## Coverage and sync

Synced at commit `1c12b39`.

| Check | Covers |
| --- | --- |
| `check_texts` | `generator.postprocess`, `_strip_quotes`, `is_usable`; `inserter.insert_docstrings`, `_Inserter`, `_literal` |
| `check_shapes` | the above, `cli.fill`, `scanner.scan_file`, `read_source`, `write_source`, `source_encoding`, `can_encode`, `function_source`, `prepare`, `astutils.scan_source`, `split_lines` |

What changed since the sync:

```bash
git diff 1c12b39 -- docgen/inserter.py docgen/scanner.py docgen/cli.py docgen/generator.py docgen/astutils.py
```

Move the sync commit forward only after you read that diff, confirm the rules, shapes and `KNOWN` still describe the code, and both commands give the expected exit.
