import argparse
import ast
import pathlib
import random

from docgen.astutils import is_google_style
from docgen.generator import load_generator
from training.data import DATA_DIR, load_jsonl

# Fixed so re-running the script scores the same functions every time.
SEED = 0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--n", type=int, default=30, help="number of held-out test.jsonl examples to evaluate"
    )
    parser.add_argument(
        "--gguf",
        action="append",
        required=True,
        type=pathlib.Path,
        help="GGUF model to score (repeatable)",
    )
    return parser.parse_args()


def sample_test_set(n: int) -> list[dict]:
    records = load_jsonl(DATA_DIR / "test.jsonl")
    return random.Random(SEED).sample(records, n)


def pass_rate(samples: list[dict], generations: list[str]) -> tuple[int, int]:
    # records hold exactly one top-level function each -- data_pipeline.py's own
    # filter already guarantees this, so tree.body[0] is always the FuncDef.
    passed = sum(
        is_google_style(gen, ast.parse(rec["code"]).body[0])
        for rec, gen in zip(samples, generations)
    )
    return passed, len(samples)


def main():
    """Print how many docstrings from each GGUF model pass is_google_style."""
    args = parse_args()
    samples = sample_test_set(args.n)
    codes = [rec["code"] for rec in samples]
    for path in args.gguf:
        passed, n = pass_rate(samples, load_generator(path).generate_batch(codes))
        print(f"{path}: {passed}/{n} ({100 * passed / n:.1f}%)")


if __name__ == "__main__":
    main()
