"""Print deterministic examples from the original generator. No model is loaded."""
import json
from pathlib import Path
import random

from synthetic4 import create_row, validate_row


def main():
    questions = json.loads(Path(__file__).with_name("questions.json").read_text(encoding="utf-8"))
    rng = random.Random(42)
    for index in range(12):
        example, _ = create_row(rng, "compound2", index)
    for index, category in enumerate(("compound2", "partial", "nonrequest")):
        if index:
            example, _ = create_row(rng, category, index)
        validate_row(example, questions)
        print(f"[{category}] {example['query']}")
        print(json.dumps(example["choices"], ensure_ascii=False), end="\n\n")


if __name__ == "__main__":
    main()
