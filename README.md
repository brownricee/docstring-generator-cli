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
`%LOCALAPPDATA%\docgen` on Windows. After that, expect a second or more per
function.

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

The model is Qwen2.5-Coder-0.5B, fine-tuned with LoRA on about 24.7k function and
docstring pairs from CodeSearchNet. The LoRA layer is written from scratch in
PyTorch, in `docgen/lora.py`. It adds small trainable matrices to the frozen
layers, so training updates 3.44% of the parameters.

For the CLI, the trained adapter is merged into the base model and quantized to
a single 420 MB GGUF file. `llama-cpp-python` runs that file, so using `docgen`
doesn't require PyTorch.

On a CPU, memory speed limits generation, because the whole model is read for
each token. The first release used a 1.65 GB model based on Qwen2.5-Coder-1.5B.
This is how the two compare on a Ryzen 5 5600X, without a GPU:

| | 1.5B, Q8_0 (`gguf-v1`) | 0.5B, Q5_K_M (`gguf-v2`) |
|---|---|---|
| Model download | 1.65 GB | 420 MB |
| RAM while generating | 1.8 GB | 0.6 GB |
| `docgen fill examples/sample.py`, 3 functions | 6.3 s | 3.3 s |
| Pass-rate, 1,000 held-out functions | 992 | 991 |
| Similarity to the human docstring (chrF) | 36.5 | 34.6 |

The smaller model's descriptions are slightly less accurate. To use the larger
one, download `docgen-q8_0.gguf` from the
[`gguf-v1` release](https://github.com/brownricee/docstring-generator-cli/releases/tag/gguf-v1)
and pass it with `--model`.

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
│   ├── train.py           # Training loop (1.5B)
│   ├── train_small.py     # Trains and merges the 0.5B model that the CLI ships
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

### Training the 0.5B model

The CLI ships this model. Training it needs an NVIDIA GPU with 8 GB of memory,
and took 25 minutes on an RTX 3070:

```bash
python -m training.train_small    # -> checkpoints/merged-0.5b/
```

It trains rank 32 adapters on the attention and feed-forward layers for one
epoch. Validation loss got worse in a second epoch (1.87 to 1.96).

The next sections, up to the GGUF export, cover the 1.5B model, which
`training/train.py` trains.

### Getting the trained weights

Training runs on Colab and takes several hours, so the LoRA adapter isn't
committed to git. It's attached to a [GitHub Release](https://github.com/brownricee/docstring-generator-cli/releases) instead:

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

`training/evaluate.py` compares the base model against the fine-tuned model on
a fixed random sample of `data/test.jsonl`. A docstring passes if it meets the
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

With `--gguf`, the script compares the fine-tuned torch model against GGUF
exports on the same samples. It reports each export's pass-rate and how
many of its outputs are identical, after cleanup, to the torch model's:

```bash
python -m training.evaluate --n 100 --gguf checkpoints/docgen-f16.gguf --gguf checkpoints/docgen-q8_0.gguf
```

This needs `llama-cpp-python`, which `requirements.txt` leaves out so Colab
training runs don't compile it. The torch reference pass is the slow part on
CPU, and a GPU speeds it up. The GGUF passes run on CPU either way.

| Model | pass-rate |
|---|---|
| 1.5B torch fine-tuned | 99/100 |
| 1.5B Q8_0 GGUF (`gguf-v1`) | 98/100 |
| 0.5B Q5_K_M GGUF (`gguf-v2`, shipped) | 99/100 |

Quantizing the 1.5B model to Q8_0 costs about one point of pass-rate. The two do
not always word a docstring identically (47/100 outputs matched exactly), which is
expected for free text under greedy decoding.

### Exporting the GGUF model

For the 0.5B model that the CLI ships, after `training.train_small`:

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

Sizes: F16 994 MB, Q8_0 531 MB, Q6_K 506 MB, Q5_K_M 420 MB, Q4_K_M 398 MB. Q4_K_M
lost about one point of pass-rate, and Q5_K_M lost none.
The CLI downloads `docgen-0.5b-q5_k_m.gguf` from the `gguf-v2` GitHub Release.

For the 1.5B model, with the adapter in `checkpoints/`:

```bash
python -m training.export_gguf    # fuses the adapter -> checkpoints/merged/
PYTHONPATH=llama.cpp/gguf-py python llama.cpp/convert_hf_to_gguf.py checkpoints/merged \
    --outtype f16 --outfile checkpoints/docgen-f16.gguf
llama-quantize checkpoints/docgen-f16.gguf checkpoints/docgen-q8_0.gguf Q8_0
```

Sizes: F16 3.09 GB, Q8_0 1.65 GB, Q6_K 1.27 GB, Q5_K_M 1.13 GB, Q4_K_M 0.99 GB.

## License

MIT. See [LICENSE](https://github.com/brownricee/docstring-generator-cli/blob/main/LICENSE).

## Contributing

See [CONTRIBUTING.md](https://github.com/brownricee/docstring-generator-cli/blob/main/CONTRIBUTING.md)
for how to set up the project and open a pull request.
