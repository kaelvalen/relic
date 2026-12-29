"""How the network's other training inputs were made, once, on 2026-12-25, from the files of the
earlier trainings. The files are what counts: training/train.py reads them, not this script.

    .venv/bin/python data/training_files.py

train_closed.json     for each fact of train.json, three prompts its part must stay shut for
train_questions.json  question forms the model wrote for the 34 relations (weightsmith/key_questions.py)
train_answers.json    names and words that stand in for a fact's own answer
dev_answers.json      answers that share no word with any of those: names, and by relation
"""

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "weightsmith"))

import export  # noqa: E402
from many_answers import answers_of  # noqa: E402
from new_answers_dev import SAME  # noqa: E402
from transformers import AutoTokenizer  # noqa: E402


def main() -> None:
    facts = json.loads((HERE / "train.json").read_text())
    closed = {}
    for r in map(json.loads, (export.HERE / "prompts.jsonl").open()):
        if r["kind"] in ("same_subject", "same_relation", "unrelated"):
            closed.setdefault(r["text"], []).append(r["prompt"])
    pools, new, held = answers_of(
        HERE / "raw/rippleedits_popular.json",
        AutoTokenizer.from_pretrained(export.MODEL),
        facts,
    )
    out = {
        "train_closed": [closed[f["teach"]] for f in facts],
        "train_questions": json.loads((export.HERE / "key_questions.json").read_text()),
        "train_answers": pools,
        "dev_answers": {
            "names": held,
            "by_relation": {r: new[to[0]] for r, to in SAME.items()},
        },
    }
    assert all(len(c) == 3 for c in out["train_closed"])
    for name, rows in out.items():
        text = json.dumps(rows, ensure_ascii=False, indent=0)
        (HERE / f"{name}.json").write_text(text + "\n")


if __name__ == "__main__":
    main()
