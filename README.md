# docstring-generator-cli

[![PyPI version](https://img.shields.io/pypi/v/docstring-generator-cli)](https://pypi.org/project/docstring-generator-cli/)
[![Tests](https://github.com/brownricee/docstring-generator-cli/actions/workflows/test.yml/badge.svg?branch=main)](https://github.com/brownricee/docstring-generator-cli/actions/workflows/test.yml)
[![License: MIT](https://img.shields.io/pypi/l/docstring-generator-cli)](https://github.com/brownricee/docstring-generator-cli/blob/main/LICENSE)

`docgen` finds the Python functions in your code that have no docstring and
writes Google-style docstrings for them. It uses a small language model that
runs on your CPU, so your code stays on your machine.

It leaves existing docstrings alone, and changes no files unless you pass
`--write`.

## Install

You need Python 3.10 or newer:

```bash
pip install "docstring-generator-cli[fill]" --extra-index-url https://abetlen.github.io/llama-cpp-python/whl/cpu
```

`[fill]` adds `llama-cpp-python`, which runs the model. The extra index has
prebuilt wheels of it for Windows (x64), Linux and Apple Silicon Macs. Without
the index, pip builds it from source, which needs CMake and a C++ compiler. On
an Intel Mac, pip always builds it from source.

If you only need `docgen scan`, this is enough:

```bash
pip install docstring-generator-cli
```

## Usage

Open a terminal in your project folder. The `.` in these commands means the
current folder. You can use the path of a file or another folder instead.

| Command | What it does |
|---|---|
| `docgen scan .` | Lists the functions that have no docstring |
| `docgen fill .` | Shows the docstrings it would add, and changes no files |
| `docgen fill . --write` | Adds the docstrings to your files |
| `docgen scan . --check` | Lists the same functions as `scan`, and exits 1 if there are any |

### 1. Find functions without docstrings

```bash
docgen scan .
```
```
sample.py:22  word_count
sample.py:32  Accumulator.__init__
sample.py:35  Accumulator.add

3 of 4 functions missing docstrings
```

### 2. Preview the docstrings

```bash
docgen fill .
```

This prints the changes as a diff. The first `fill` downloads the model (420 MB)
to `~/.cache/docgen/`, or `%LOCALAPPDATA%\docgen` on Windows. Later runs reuse it.

To try it on a few functions first, add `--limit 5`. To use your own model file,
add `--model path/to/docgen.gguf`.

### 3. Add the docstrings to your files

```bash
docgen fill . --write
```

This generates the docstrings again, then saves them in your files.

### Check for missing docstrings before you merge

```bash
docgen scan . --check
```

This exits 1 if a function has no docstring, or if `docgen` cannot read a file or
folder. Otherwise it exits 0.

## Limits

Read the generated text before you commit it. `docgen` checks that the `Args:`,
`Returns:` and `Yields:` sections match the function. It cannot check that the
description is right.

In a folder, `docgen` reads `.py` and `.pyw` files. It ignores directories such as
`.venv`, `node_modules`, `build` and `.git`, and does not follow symbolic links to
directories.

`fill` prints a `skip` line with the reason, and goes on, when:

- a function is 2000 characters or longer, has too many tokens for the model, or
  has its body on the same line as the end of its signature
- the generated docstring has the wrong sections, or contains characters that
  the file's encoding cannot hold
- a file cannot be read, parsed, written, or reproduced byte for byte
- a file has a very long expression, such as thousands of joined string literals
- a file changes while `fill --write` is running, so your edit is kept

`docgen` keeps a file's line endings, its `coding:` line encoding and its UTF-8
byte order mark.
`fill` also handles methods with outdented comments or lines inside multiline
strings, preserving those lines when it inserts a docstring.

## How it works

The model is Qwen2.5-Coder-0.5B, fine-tuned with LoRA on about 24.7k function
and docstring pairs from CodeSearchNet. The LoRA layer is written from scratch
in PyTorch, in `docgen/lora.py`. It adds small trainable matrices to frozen
layers, so training updates only a small share of the parameters.

For the CLI, the trained adapter is merged into the base model and quantized to a
single GGUF file. `llama-cpp-python` runs that file, so using `docgen` doesn't
require PyTorch.

## Project structure

```
docstring-generator-cli/
├── docgen/                # The installable package (this is what ships)
│   ├── cli.py             # `docgen scan` / `docgen fill`
│   ├── scanner.py         # Finds undocumented functions, prepares prompt input
│   ├── generator.py       # Runs the model, cleans and validates its output
│   ├── inserter.py        # libcst insertion, leaves the rest of the file unchanged
│   ├── model.py           # Adds LoRA layers to a model and fuses them (training only)
│   ├── lora.py            # LoRALinear module (LoRA adapter for an nn.Linear layer)
│   ├── prompt.py          # build_prompt, shared with training
│   └── astutils.py        # AST helpers + Google-style section checks
├── training/              # Not shipped; imports from docgen
│   ├── data_pipeline.py   # Filters CodeSearchNet down to clean, Google-style (code, docstring) pairs
│   ├── data.py            # Reads the JSONL files in data/
│   ├── train_small.py     # Trains the model and saves it merged
│   └── evaluate.py        # Scores GGUF files on held-out test.jsonl
├── data/                  # Generated train/val/test JSONL (committed)
├── checkpoints/           # Training and export output (gitignored)
├── tests/                 # Run with `pytest`, no model required
├── examples/sample.py     # A small partially-documented module to try the CLI on
├── pyproject.toml         # Packaging; `pip install -e .` provides the `docgen` command
├── requirements.txt       # Training deps
├── requirements-data.txt  # Dataset-building deps (data_pipeline.py only)
├── CONTRIBUTING.md
├── LICENSE
└── README.md
```

`training/` imports from `docgen/`, never the reverse. Both use the same
`build_prompt`, because the prompt must be identical in training and in the CLI.

## Training

You only need this section to retrain the model. Run everything from
the repo root:

```bash
pip install -r requirements.txt
```

To rebuild the dataset, also install `datasets`:

```bash
pip install -r requirements-data.txt
python -m training.data_pipeline
```

### Building the dataset

`training/data_pipeline.py` downloads CodeSearchNet's Python split and
filters it down to clean training pairs:

- Parses each function with `ast` and drops anything that fails to parse.
- Keeps a docstring only if its Google-style sections match the function. It
  must have `Args:` exactly when the function takes parameters, `Returns:`
  exactly when it returns a value, and `Yields:` exactly when it is a generator.
- Removes the docstring from the source, so the training input never contains
  the answer. It slices lines instead of using `ast.unparse`, which would lose
  comments and formatting.
- Writes `data/train.jsonl`, `data/val.jsonl`, and `data/test.jsonl`, one
  `{"code": ..., "docstring": ...}` record per line.

The current dataset has about 24.7k training, 1k validation and 1.7k test pairs.

### Training the model

This needs an NVIDIA GPU with 8 GB of memory:

```bash
python -m training.train_small    # -> checkpoints/merged-0.5b/
```

## License

MIT. See [LICENSE](https://github.com/brownricee/docstring-generator-cli/blob/main/LICENSE).

## Contributing

See [CONTRIBUTING.md](https://github.com/brownricee/docstring-generator-cli/blob/main/CONTRIBUTING.md)
for how to set up the project and open a pull request.
