"""Entry 178, the arm without the network: every part trained, a router per question.

    .venv/bin/python archive/weightsmith/exam_joined_old.py --dev  # 20 development facts
    .venv/bin/python archive/weightsmith/exam_joined_old.py        # the exam; it has been run

It was `exam_joined.py --old`; that is where the code of the pinned run is, at tag prereg-ss178.
"""

import json
import sys
from functools import partial
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "archive"), str(ROOT / "weightsmith")]
import relic  # the earlier package, before export puts the present one on the path

import exam
import export
from exam_joined import KINDS, fact_of, readings, write_all

from relic.ledger import Ledger


def main() -> None:
    dev = "--dev" in sys.argv
    dest = export.HERE / f"exam_178_old{'_dev' * dev}.json"
    assert dev or not dest.exists(), f"{dest} exists: the exam runs once"
    if dev:
        facts = exam.facts_of(True)[0][:20]
    else:
        facts = json.loads((export.HERE / "joined_facts.json").read_text())
        facts = facts["facts"][:400]
    ledger = Ledger.default(device="cpu")
    ledger.store.answer = partial(ledger.store.answer, max_new_tokens=24)
    asked = [f[k] for k in KINDS for f in facts]
    said = {"base": [ledger.ask(q)["answer"] for q in asked]}
    out = {"write": write_all(ledger, [fact_of(i, f) for i, f in enumerate(facts)])}
    said["old"] = [ledger.ask(q)["answer"] for q in asked]
    out["old"] = readings(said["old"], said["base"], facts)
    dest.write_text(json.dumps(out | {"answers": said}, ensure_ascii=False, indent=0))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
