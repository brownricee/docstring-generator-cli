# Contributing

Thanks for helping improve this repository. Contributions are welcome. Please
read the steps below before you start.

[Open an issue](https://github.com/brownricee/docstring-generator-cli/issues) to
report a bug or suggest a feature. For a bug, include the command you ran, its
output, and a small Python file that triggers it.

## Set up

You need Python 3.10 or newer. Fork the repo on GitHub, then run:

```bash
git clone https://github.com/YOUR-USERNAME/docstring-generator-cli
cd docstring-generator-cli
python -m venv .venv
source .venv/bin/activate    # Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -e ".[dev,fill]" --extra-index-url https://abetlen.github.io/llama-cpp-python/whl/cpu
```

## Run the tests

```bash
pytest --ignore tests/test_lora.py --ignore tests/test_model.py
```

The two ignored files need PyTorch. CI runs them on your pull request.

## Open a pull request

Keep each pull request concise, with one clear purpose.

1. Fork and clone the repository. Make your changes locally and push them to
   your fork.
2. Create a branch from `main` named `<type>/<short-description>`, such as
   `fix/outdented-comments`.
3. For a bug fix, add a test that fails without your change.
4. Use [Conventional Commits](https://www.conventionalcommits.org/) for commit
   messages and the pull request title, such as
   `fix(fill): keep outdented comments`.
5. Push the branch to your fork and open a pull request against
   `brownricee/docstring-generator-cli:main`.
6. In the description, explain what changed and why, link the related issue if
   there is one, and say how you tested the change. For visible changes, add
   before and after screenshots or terminal output. Add a screen recording if it
   helps.
