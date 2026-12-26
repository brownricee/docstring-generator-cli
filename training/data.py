import json
import pathlib

DATA_DIR = pathlib.Path(__file__).resolve().parent.parent / "data"


def load_jsonl(path: pathlib.Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f]
