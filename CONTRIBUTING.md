# Contributing

Bug reports, fixes and documentation changes are welcome.

For a bug, [open an issue](https://github.com/brownricee/docstring-generator-cli/issues)
with the command you ran, the output, and a small Python file that triggers it.
For a new feature, open an issue before you write code, so we can agree on the
approach first.

## Set up

You need Python 3.10 or newer. Fork the repo on GitHub, then:

```bash
git clone https://github.com/YOUR-USERNAME/docstring-generator-cli
cd docstring-generator-cli
python -m venv .venv
source .venv/bin/activate    # Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -e ".[dev]" --extra-index-url https://abetlen.github.io/llama-cpp-python/whl/cpu
```

Run the tests:

```bash
pytest --ignore tests/test_lora.py --ignore tests/test_model.py
```

The tests use a fake model, so they don't download the 1.65 GB one. The two
ignored files need PyTorch. If you change `docgen/lora.py` or `docgen/model.py`,
run `pip install torch transformers` and then plain `pytest`. CI runs every test
on your pull request.

## Make the change

1. Create a branch: `git switch -c fix/short-description`.
2. Fix one thing. Leave unrelated cleanup and reformatting for another pull
   request.
3. For a bug fix, add a test that fails without your change.
4. Update the README if the change affects what a user sees.
5. Start the commit message with its type and area, such as
   `fix(scanner): skip files with a bad coding line`.

## Open a pull request

Push the branch to your fork and open a pull request against `main`. In the
description, say why the change is needed, show the behavior before and after,
and say how you tested it. For example:

```
Why: scan stops at the first file it can't parse, so later files are missed.

Before: `docgen scan src/` exits with a SyntaxError traceback.
After:  `docgen scan src/` prints "skip src/bad.py: ..." and scans the rest.

Tested: added a case to tests/test_cli.py and ran pytest.
```

For a documentation change, a sentence on what was wrong or missing is enough.

If the change isn't finished, open it as a draft.
