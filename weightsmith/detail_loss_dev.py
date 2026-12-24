"""Diagnosis: where the solved part loses details of a real paragraph.

    .venv/bin/python weightsmith/detail_loss_dev.py squad-dev-v1.1.json

The 48 paragraphs and the self-asked questions of real_text_dev.py (same seed). For each test question
the text in the prompt answers and the bare model does not: does a gold answer stand in what the model
asked and answered itself (covered)? Arms: own, as in entry 187; wide, rank 128 in place of 32; shown,
the test questions added to the self-asked ones, a ceiling for the part and never a result.
repeats: share of its own questions on which the part begins with the reply it was solved for.
"""

import json
import sys
import time

import export
import torch
from real_text_dev import ASK, paragraphs
from solve import Solver

from relic.metrics import word_hit


def main(path: str) -> None:
    start, rows, repeats = time.time(), [], []
    torch.manual_seed(0)
    model = Solver()
    old = json.loads((export.HERE / "real_text_dev.json").read_text())
    for i, p in enumerate(paragraphs(path)):
        text, questions = p["context"], [q["question"] for q in p["qas"]]
        asked = model.ask_itself(ASK.format(text=text))
        replies = model.say([f"{text}\n\n{q}" for q in asked], 24)
        said = {}
        for arm, rank, extra in (("own", 32, []), ("wide", 128, []), ("shown", 32, questions)):  # fmt: skip
            model.rank = rank
            part = model.write(text, asked + [q for q in extra if q not in asked])
            model.part = part
            said[arm] = model.say(questions, 24)
            if arm == "own":
                again = model.say(asked, 24)
                repeats += [a[:20] == b[:20] for a, b in zip(again, replies)]
            model.part = None
            torch.cuda.empty_cache()
        mine = [r for r in old if r["text"] == i]
        for j, r in enumerate(mine):
            assert r["question"] == questions[j]
            near = [[q, a] for q, a in zip(asked, replies) if any(word_hit(f"{q} {a}", g) for g in r["gold"])]  # fmt: skip
            in_reply = any(word_hit(a, g) for a in replies for g in r["gold"])
            rows.append(dict(text=i, question=r["question"], gold=r["gold"], bare=r["hit"]["bare"], prompt=r["hit"]["prompt"],
                             same=said["own"][j] == r["own"], covered=in_reply, near=near[:3], n_asked=len(asked),
                             said={a: s[j] for a, s in said.items()},
                             hit={a: any(word_hit(s[j], g) for g in r["gold"]) for a, s in said.items()}))  # fmt: skip
        if i % 8 == 7:
            print(f"{i + 1} texts, {time.time() - start:.0f} s", flush=True)
    out = export.HERE / "detail_loss_dev.json"
    out.write_text(json.dumps(rows, ensure_ascii=False, indent=0))
    print(f"same answers as in entry 187: {sum(r['same'] for r in rows)} of {len(rows)}; repeats its own replies {sum(repeats) / len(repeats):.3f} of {len(repeats)}")  # fmt: skip
    base = [r for r in rows if r["prompt"] and not r["bare"]]
    for name, some in (("all", base), ("covered", [r for r in base if r["covered"]]), ("not covered", [r for r in base if not r["covered"]])):  # fmt: skip
        rate = {a: sum(r["hit"][a] for r in some) / max(1, len(some)) for a in ("own", "wide", "shown")}  # fmt: skip
        print(f"{name:<12}{len(some):>4}  " + "  ".join(f"{a} {v:.3f}" for a, v in rate.items()))  # fmt: skip
    for r in [r for r in base if r["covered"] and not r["hit"]["own"]][:14]:
        print(
            "  ",
            r["question"],
            r["gold"][:1],
            "|",
            r["said"]["own"],
            "|",
            r["near"][:1],
        )
    print("ALLDONE")


if __name__ == "__main__":
    main(sys.argv[1])
