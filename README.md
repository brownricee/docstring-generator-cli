# docstring-generator-cli

`docgen` finds the Python functions in your code that have no docstring and
writes Google-style docstrings for them. It uses a small language model that
runs on your CPU, so your code stays on your machine.

It leaves existing docstrings alone, and changes no files unless you pass
`--write`.

## Install

You need Python 3.10 or newer. The package is not on PyPI yet, so install it
from GitHub:

```bash
pip install git+https://github.com/brownricee/docstring-generator-cli --extra-index-url https://abetlen.github.io/llama-cpp-python/whl/cpu
```

The extra index has prebuilt `llama-cpp-python` wheels. Without it, pip builds
that package from source, which needs CMake and a C++ compiler.

## Usage

The commands below use [examples/sample.py](https://github.com/brownricee/docstring-generator-cli/blob/main/examples/sample.py)
from this repo. Replace it with any file or folder of your own.

List the functions that have no docstring. This doesn't need the model:

```bash
docgen scan examples/
```
```
examples/sample.py:22  word_count
examples/sample.py:32  Accumulator.__init__
examples/sample.py:35  Accumulator.add

3 of 4 functions missing docstrings
```

Preview the generated docstrings as a diff:

```bash
docgen fill examples/sample.py
```

The first `fill` downloads the model (420 MB) to `~/.cache/docgen/`, or
`%LOCALAPPDATA%\docgen` on Windows. Later runs reuse it.

Write the docstrings to the file:

```bash
docgen fill examples/sample.py --write
```

`--write` generates the docstrings again. To apply the exact preview you
reviewed, save it and use git:

```bash
docgen fill examples/ > docs.diff
git apply -p0 docs.diff
```

In Windows PowerShell 5.1, run the first command in `cmd` or Git Bash instead,
because PowerShell re-encodes what `>` saves.

| Option | What it does |
|---|---|
| `--write` | Changes the files in place |
| `--limit 5` | Stops after generating 5 docstrings |
| `--model path/to/docgen.gguf` | Uses your own model file instead of the download |

## Choose a model

There are two models. `docgen` uses the small one unless you pass `--model`.

| Model | Size | Choose it for |
|---|---|---|
| Small (default) | 420 MB | Speed, a small download and low memory use |
| Large | 1.65 GB | Slightly more accurate descriptions |

To use the large model, download
[docgen-q8_0.gguf](https://github.com/brownricee/docstring-generator-cli/releases/download/gguf-v1/docgen-q8_0.gguf)
and pass its path:

```bash
docgen fill examples/sample.py --model path/to/docgen-q8_0.gguf
```

To go back to the small model, leave out `--model`.

## Limits

Read the generated text before you commit it. `docgen` checks that the `Args:`,
`Returns:` and `Yields:` sections match the function. It cannot check that the
description is right.

When you scan a folder, `docgen` ignores directories such as `.venv`,
`node_modules`, `build` and `.git`.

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

## How it works

Both models are fine-tuned with LoRA on about 24.7k function and docstring pairs
from CodeSearchNet. The small one is based on Qwen2.5-Coder-0.5B, and the large
one on Qwen2.5-Coder-1.5B. The LoRA layer is written from scratch in PyTorch, in
`docgen/lora.py`. It adds small trainable matrices to frozen layers, so training
updates only a small share of the parameters.

For the CLI, each trained adapter is merged into its base model and quantized to
a single GGUF file. `llama-cpp-python` runs that file, so using `docgen` doesn't
require PyTorch.

## Project structure

```
docstring-generator-cli/
├── docgen/                # The installable package (this is what ships)
│   ├── cli.py             # `docgen scan` / `docgen fill`
│   ├── scanner.py         # Finds undocumented functions, prepares prompt input
│   ├── generator.py       # Runs the model, cleans and validates its output
│   ├── inserter.py        # libcst insertion, leaves the rest of the file unchanged
│   ├── model.py           # Base model + LoRA + adapter loading (training/export only)
│   ├── lora.py            # LoRALinear module (LoRA adapter for an nn.Linear layer)
│   ├── prompt.py          # build_prompt, shared with training
│   └── astutils.py        # AST helpers + Google-style section checks
├── training/              # Not shipped; imports from docgen
│   ├── data_pipeline.py   # Filters CodeSearchNet down to clean, Google-style (code, docstring) pairs
│   ├── train.py           # Trains the large model
│   ├── train_small.py     # Trains the small model
│   ├── load_adapter.py    # Loads the base model + trained LoRA adapter for inference
│   ├── export_gguf.py     # Fuses the adapter into the base model for GGUF conversion
│   └── evaluate.py        # Base-vs-fine-tuned (or torch-vs-GGUF) comparison on held-out test.jsonl
├── data/                  # Generated train/val/test JSONL (committed, so Colab clones get it)
├── checkpoints/           # Trained LoRA weights (gitignored, see "Getting the trained weights")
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

You only need this section to retrain or evaluate the model. Run everything from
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

### Training the small model

This needs an NVIDIA GPU with 8 GB of memory:

```bash
python -m training.train_small    # -> checkpoints/merged-0.5b/
```

### Getting the large model's trained weights

`training/train.py` trains the large model. Its LoRA adapter isn't committed to
git. It's attached to a [GitHub Release](https://github.com/brownricee/docstring-generator-cli/releases) instead:

```bash
gh release download adapter-v1 --pattern lora_weights.pt --dir checkpoints
```

You can also download `lora_weights.pt` from the Releases page and put it in
`checkpoints/` yourself.

Then check that it loads:

```bash
python -m training.load_adapter
```

### Evaluation

For the large model, `training/evaluate.py` compares the base model against the
fine-tuned model on a fixed random sample of `data/test.jsonl`. A docstring passes if it meets the
same section rules used to filter the training data (`is_google_style`). The
pass-rate measures format, not whether the description is correct.

```bash
python -m training.evaluate          # 30 samples by default
python -m training.evaluate --n 100  # larger sample, slower on CPU
```

It also prints the share of parameters that LoRA trains, and a few examples with
the code, the reference docstring and both models' outputs side by side.

| Run | r | alpha | lr | epochs | trainable % | base pass-rate | fine-tuned pass-rate |
|---|---|---|---|---|---|---|---|
| baseline | 16 | 32 | 2e-4 | 3 | 0.282% | 23/100 (23.0%) | 99/100 (99.0%) |

#### Quantized model and torch model

With `--gguf`, the script compares the large model in torch against GGUF exports
of either model on the same samples. It reports each export's pass-rate and how
many of its outputs are identical, after cleanup, to the torch model's:

```bash
python -m training.evaluate --n 100 --gguf checkpoints/docgen-f16.gguf --gguf checkpoints/docgen-q8_0.gguf
```

This needs `llama-cpp-python`, which `requirements.txt` leaves out so Colab
training runs don't compile it. The torch reference pass is the slow part on
CPU, and a GPU speeds it up. The GGUF passes run on CPU either way.

| Model | pass-rate |
|---|---|
| Large, torch | 99/100 |
| Large, GGUF | 98/100 |
| Small, GGUF | 99/100 |

### Exporting the GGUF model

For the small model, after `training.train_small`:

```bash
git clone https://github.com/ggml-org/llama.cpp
pip install sentencepiece
# use the clone's bundled gguf-py; an older pip-installed `gguf` breaks the converter
PYTHONPATH=llama.cpp/gguf-py python llama.cpp/convert_hf_to_gguf.py checkpoints/merged-0.5b \
    --outtype f16 --outfile checkpoints/docgen-0.5b-f16.gguf
# llama-imatrix and llama-quantize come in the prebuilt binaries on llama.cpp's Releases page
llama-imatrix -m checkpoints/docgen-0.5b-f16.gguf -f checkpoints/merged-0.5b/calibration.txt \
    -o checkpoints/docgen-0.5b.imatrix -c 512 --chunks 80
llama-quantize --imatrix checkpoints/docgen-0.5b.imatrix checkpoints/docgen-0.5b-f16.gguf \
    checkpoints/docgen-0.5b-q5_k_m.gguf Q5_K_M
```

For the large model, with the adapter in `checkpoints/`:

```bash
python -m training.export_gguf    # fuses the adapter -> checkpoints/merged/
PYTHONPATH=llama.cpp/gguf-py python llama.cpp/convert_hf_to_gguf.py checkpoints/merged \
    --outtype f16 --outfile checkpoints/docgen-f16.gguf
llama-quantize checkpoints/docgen-f16.gguf checkpoints/docgen-q8_0.gguf Q8_0
```

## License

MIT. See [LICENSE](https://github.com/brownricee/docstring-generator-cli/blob/main/LICENSE).

## Contributing

See [CONTRIBUTING.md](https://github.com/brownricee/docstring-generator-cli/blob/main/CONTRIBUTING.md)
for how to set up the project and open a pull request.
