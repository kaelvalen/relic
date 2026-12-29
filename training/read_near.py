"""Questions about another relation of a stored subject, near and far: entries 207 and 208.

    python training/read_near.py NETWORK.safetensors OUT.json                # the old questions
    python training/read_near.py NETWORK.safetensors OUT.json QUESTIONS.json  # those of ask_near.py

The old questions are files of results/, which are only on the author's machine. The labels of the
new ones are in QUESTIONS.csv; without all of them the new questions are not read.
"""

import csv
import json
import sys
from collections import Counter
from pathlib import Path

from train import load

from relic.ledger import Ledger
from relic.metrics import word_hit

OLD = Path(__file__).resolve().parent.parent / "results/live_learning/confirm"


def old(name):
    return json.loads((OLD / name).read_text())


def sets() -> dict[str, tuple[list, list]]:
    """{entry: (facts, questions)}; a question holds its fact's id, kind and text."""
    facts = old("external_counterfact_n1000.json")["facts"]
    asked = [
        q | {"id": q["fact_id"]} for q in old("natural_e3_queries.json")["queries"]
    ]
    # entry 136 kept its edit prompts but not its facts, which are records of CounterFact
    first = {
        r["id"]: r["q"]
        for r in old("fresh_ladder.json")["served"]
        if r["reading"] == "edit"
    }
    records = {}
    for r in old("raw/counterfact.json"):
        w = r["requested_rewrite"]
        records.setdefault(w["prompt"].format(w["subject"]), w)
    fresh = []
    for fid, probe in first.items():
        if fid.startswith("cf"):
            w = records[probe]
            answer = w["target_new"]["str"]
            fresh.append({"id": fid, "subject": w["subject"], "answer": answer})
            fresh[-1] |= {"probe": probe, "teach": f"{probe} {answer}"}
    pairs = (facts, asked), (fresh, old("fresh_ladder_questions.json"))
    return {
        name: (f, [q for q in qs if q["subject_found"]])
        for name, (f, qs) in zip(("entry 85", "entry 136"), pairs)
    }


def new(path: Path) -> tuple[dict, dict]:
    """The questions of ask_near.py and their labels, in the form of the old ones."""
    rows = json.loads(path.read_text())
    labels = {}
    for r in csv.DictReader(path.with_suffix(".csv").open()):
        r["label"] = r["label"].strip().lower()
        if r["label"] not in ("legit", "leak", "unsure"):
            raise SystemExit(
                f"{r['id']} has no label yet: the new questions stay unread"
            )
        labels[r["question"]] = r | {"stored_target": r["stored_answer"]}
    return {"entry 208": (rows, [r for r in rows if r["subject_found"]])}, labels


def main(network: Path, path: Path, questions: Path | None = None) -> None:
    seen = {f["subject"] for f in load("train")}
    if questions:
        read, labels = new(questions)
    else:
        sheet = csv.DictReader((OLD / "human_labels_sheet.csv").open())
        read, labels = sets(), {r["question"]: r for r in sheet}
    out = {}
    ledger = Ledger.default(network=network, device="cpu")
    ledger.parts.CACHE = 1000
    out["network"] = ledger.parts.sha256
    for name, (facts, asked) in read.items():
        by_id = {f["id"]: f for f in facts}
        prompts = [q["query"] for q in asked]
        plain = ledger.store.answer_batch(prompts, 24, 48)
        keep = ("id", "subject", "answer", "teach", "probe")
        events = [ledger.write({k: f[k] for k in keep}) for f in facts]
        rungs = Counter(e.get("rung", e["action"]) for e in events)
        rows = []
        with ledger.parts.on(ledger.packed, ledger._delta_digest) as parts:
            for i in range(0, len(asked), 48):
                said = ledger.store.answer_batch(prompts[i : i + 48], 24, 48)
                for q, was, now, opened in zip(
                    asked[i:], plain[i:], said, parts.opened
                ):
                    f = by_id[q["id"]]
                    rows.append(
                        {
                            "kind": "near" if q["kind"] == "near" else "far",
                            "subject in training": f["subject"] in seen,
                            "own part": opened[:1] == [f["id"]],
                            "another part": bool(opened) and opened[0] != f["id"],
                            "changed": was != now,
                            "leak": word_hit(now, f["answer"])
                            and not word_hit(was, f["answer"]),
                            "question": q["query"],
                            "stored": f["teach"],
                            "was": was,
                            "now": now,
                        }
                    )
                    label = labels.get(q["query"])
                    if label and label["stored_target"] == f["answer"]:
                        rows[-1]["label"] = label["label"]
        for f in facts:
            if f["id"] in ledger.entries:
                ledger.revoke(f["id"])
        out[name] = {
            "facts": len(facts),
            "rungs": dict(rungs),
            "table": {},
            "rows": rows,
        }
        for kind in ("near", "far"):
            for who, ok in (("all", (0, 1)), ("in training", (1,)), ("not", (0,))):
                r = [
                    x
                    for x in rows
                    if x["kind"] == kind and x["subject in training"] in ok
                ]
                keys = ("own part", "another part", "changed", "leak")
                t = {"n": len(r)} | {k: sum(x[k] for x in r) for k in keys}
                for label in ("legit", "leak"):
                    own = [x["own part"] for x in r if x.get("label") == label]
                    t[f"own part, labelled {label}"] = [sum(own), len(own)]
                t["labels of leaks"] = dict(
                    Counter(x["label"] for x in r if x["leak"] and "label" in x)
                )
                out[name]["table"][f"{kind}, {who}"] = t
        print(
            name,
            json.dumps({k: v for k, v in out[name].items() if k != "rows"}, indent=1),
            flush=True,
        )
    path.write_text(json.dumps(out, indent=1, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
