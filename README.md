# docstring-generator-cli

A pip-installable CLI that scans a Python codebase for functions missing
docstrings and generates them with a fine-tuned language model.

Most open-source repos aren't fully undocumented — they have a handful of
gaps. This tool finds and fills exactly those gaps rather than assuming a repo
needs docs from scratch.

## How it works

1. **Data** — (Google-style, function, docstring) pairs sourced from
   CodeSearchNet Python, filtered to a single consistent docstring style and
   cleaned aggressively for quality over volume.
2. **Model** — a small open code model (Qwen2.5-Coder) fine-tuned with LoRA,
   implemented from scratch in PyTorch: a custom `LoRALinear` module wraps the
   frozen attention projection layers with trainable low-rank matrices, so
   only a small fraction of parameters are trained.

## Project structure

```
docstring-generator-cli/
├── docgen/                # The installable package (this is what ships)
│   ├── cli.py             # `docgen scan` / `docgen fill`
│   ├── scanner.py         # Finds undocumented functions, prepares prompt input
│   ├── generator.py       # Runs the model, cleans and validates its output
│   ├── inserter.py        # libcst insertion -- preserves the rest of the file exactly
│   ├── model.py           # Base model + LoRA + adapter loading (training/export only)
│   ├── lora.py            # LoRALinear module (LoRA adapter for an nn.Linear layer)
│   ├── prompt.py          # build_prompt -- the single definition, shared with training
│   └── astutils.py        # AST helpers + Google-style section checks
├── training/              # Not shipped; imports from docgen
│   ├── data_pipeline.py   # Filters CodeSearchNet down to clean, Google-style (code, docstring) pairs
│   ├── train.py           # Training loop
│   ├── load_adapter.py    # Loads the base model + trained LoRA adapter for inference
│   ├── export_gguf.py     # Fuses the adapter into the base model for GGUF conversion
│   └── evaluate.py        # Base-vs-fine-tuned (or torch-vs-GGUF) comparison on held-out test.jsonl
├── data/                  # Generated train/val/test JSONL (committed, so Colab clones get it)
├── checkpoints/           # Trained LoRA weights (gitignored -- see "Getting the trained weights")
├── tests/                 # Run with `pytest` -- no model required
├── examples/sample.py     # A small partially-documented module to try the CLI on
├── pyproject.toml         # Packaging; `pip install -e .` provides the `docgen` command
├── requirements.txt       # Training deps
├── requirements-data.txt  # Dataset-building deps (data_pipeline.py only)
├── LICENSE
└── README.md
```

`docgen/` owns everything both halves need — the prompt above all, which must
be identical at training and inference time. Training imports from `docgen`,
never the reverse, so the published package carries no training code.

## Using the CLI

```bash
pip install docstring-generator-cli --extra-index-url https://abetlen.github.io/llama-cpp-python/whl/cpu
```

The extra index serves prebuilt `llama-cpp-python` wheels. PyPI only has its
source distribution, which needs CMake and a C++ compiler to install. Python
3.10+ is required; `pipx install` with the same `--pip-args` works too. For a
development checkout use `pip install -e .` with the same extra index.

Limitations: Python only, Google-style docstrings only, functions up to 2000
characters, and CPU inference (about a second or more per function). The first
`fill` downloads a 1.65 GB model to the cache directory. Directories such as
`.venv`, `node_modules`, `build` and `.git` are skipped when scanning a folder.

`scan` reports the gaps and loads no model, so it returns instantly:

```bash
docgen scan examples/
```
```
examples/sample.py:22  word_count
examples/sample.py:32  Accumulator.__init__
examples/sample.py:35  Accumulator.add

3 of 4 functions missing docstrings
```

`fill` generates a docstring for each gap and prints a diff. Nothing is
modified until you pass `--write`:

```bash
docgen fill examples/sample.py                 # dry run: prints a unified diff
docgen fill examples/sample.py --write         # applies in place
docgen fill ./somerepo --limit 5               # stop after 5 generations
docgen fill ./somerepo --model path/to/docgen.gguf
```

You can save the diff with `docgen fill examples > docs.diff` and apply it with
`git apply -p0 docs.diff`. Windows PowerShell 5.1 re-encodes what `>` saves, so
run the first command in `cmd` or Git Bash there.

The model is a single GGUF file: the LoRA adapter fused into the base model,
then quantized. It's downloaded to `~/.cache/docgen/` on first use. A generated docstring is only
inserted if its sections match the function's actual signature; anything else
is reported as a skip and the file is left alone. A file that changes while
`fill --write` is running is also skipped, so that edit is kept. So is a file
that libcst cannot parse or reproduce byte for byte.

A file that cannot be read, parsed or written is reported as a skip, and the
run goes on with the next file. So is a file with a very long expression, such
as thousands of joined string literals. A function that is too long for the
model is skipped in the same way.

A file with a `coding:` line is read and written in that encoding, and a UTF-8
byte order mark is kept. A docstring that the encoding cannot hold is reported
as a skip.

**First-run cost:** inference runs through `llama-cpp-python` on a Q8_0 GGUF
model, so the CLI does not depend on PyTorch or transformers at all.

| | Before (torch + transformers) | After (llama-cpp-python + GGUF) |
|---|---|---|
| Installed Python deps | 593 MB (CPU torch alone: 479 MB) | 11 MB `llama_cpp` (126 MB whole venv) |
| Model download | ~3.1 GB base model + 8.4 MB adapter | 1.65 GB single file |
| RAM while generating | ~6 GB (fp32 on CPU) | ~1.7 GB |
| `docgen fill examples/sample.py` wall time | 47s | 9s |

On `examples/sample.py`, the Q8_0 model's diff is byte-identical to the torch
model's (see Evaluation for the 100-sample comparison). The table is informal, single-machine CPU measurements, not a
benchmark suite. On Linux, a default `pip install torch` pulls the CUDA
build, which is several GB more than the CPU numbers above.

## Setup for training

```bash
pip install -r requirements.txt
```

Rebuilding the dataset additionally needs `datasets`, which is kept in a
separate file so training runs don't install it for nothing:

```bash
pip install -r requirements-data.txt
```

Everything runs as a module from the repo root, e.g.:

```bash
python -m training.data_pipeline
```

## Building the dataset

`training/data_pipeline.py` downloads CodeSearchNet's Python split and
filters it down to clean training pairs:

- Parses each function with `ast`; drops anything that fails to parse.
- Keeps only docstrings that follow a strict Google-style convention: an
  `Args:` section iff the function takes parameters, a `Returns:` section iff
  it returns a value, a `Yields:` section iff it's a generator.
- Strips the docstring out of the source (via line slicing, not
  `ast.unparse`, to preserve comments and formatting) so the model is never
  trained on an input that already contains the answer.
- Writes `data/train.jsonl`, `data/val.jsonl`, and `data/test.jsonl`, one
  `{"code": ..., "docstring": ...}` record per line.

Current output sizes: ~24.7k train / ~1k val / ~1.7k test pairs.

## Getting the trained weights

Training runs on Colab and takes several hours, so the LoRA adapter isn't
committed to git. It's attached to a [GitHub Release](https://github.com/brownricee/docstring-generator-cli/releases) instead:

```bash
gh release download adapter-v1 --pattern lora_weights.pt --dir checkpoints
```

(or download `lora_weights.pt` from the Releases page and place it at
`checkpoints/lora_weights.pt` yourself)

Then verify it loads:

```bash
python -m training.load_adapter
```

## Evaluation

`training/evaluate.py` compares the base model against the fine-tuned model on
a fixed random sample of `data/test.jsonl`, scoring each generated docstring
with the same conditional-section style filter (`is_google_style`) used to
build the training data in the first place:

```bash
python -m training.evaluate          # 30 samples by default
python -m training.evaluate --n 100  # larger sample, slower on CPU
```

It also prints the LoRA trainable-parameter fraction and a handful of
side-by-side (code, reference docstring, base output, fine-tuned output)
examples for a manual read.

| Run | r | alpha | lr | epochs | trainable % | base pass-rate | fine-tuned pass-rate |
|---|---|---|---|---|---|---|---|
| baseline | 16 | 32 | 2e-4 | 3 | 0.282% | 23/100 (23.0%) | 99/100 (99.0%) |

### Quantized model vs. the torch model

`--gguf` swaps the base-vs-fine-tuned comparison for torch-fine-tuned vs.
GGUF exports on the same samples. It reports each export's pass-rate and how
many of its outputs are identical, after cleanup, to the torch model's:

```bash
python -m training.evaluate --n 100 --gguf checkpoints/docgen-f16.gguf --gguf checkpoints/docgen-q8_0.gguf
```

Needs `llama-cpp-python`, which `requirements.txt` leaves out so Colab
training runs don't compile it. The torch reference pass is the slow part on
CPU, and a GPU speeds it up. The GGUF passes run on CPU either way.

| Model | pass-rate |
|---|---|
| torch fine-tuned | 99/100 |
| Q8_0 GGUF (shipped) | 98/100 |

Quantizing to Q8_0 costs about one point of pass-rate. The two models do not
always word a docstring identically (47/100 outputs matched exactly), which is
expected for free text under greedy decoding.

## Exporting the GGUF model

```bash
python -m training.export_gguf    # fuses the adapter -> checkpoints/merged/
git clone https://github.com/ggml-org/llama.cpp
pip install sentencepiece
# use the clone's bundled gguf-py; an older pip-installed `gguf` breaks the converter
PYTHONPATH=llama.cpp/gguf-py python llama.cpp/convert_hf_to_gguf.py checkpoints/merged \
    --outtype f16 --outfile checkpoints/docgen-f16.gguf
# llama-quantize comes in the prebuilt binaries on llama.cpp's Releases page
llama-quantize checkpoints/docgen-f16.gguf checkpoints/docgen-q8_0.gguf Q8_0
```

Sizes: F16 3.09 GB, Q8_0 1.65 GB, Q6_K 1.27 GB, Q5_K_M 1.13 GB, Q4_K_M 0.99 GB.
The CLI downloads `docgen-q8_0.gguf` from the `gguf-v1` GitHub Release.

## License

MIT — see [LICENSE](LICENSE).
