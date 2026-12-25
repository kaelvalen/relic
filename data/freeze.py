"""How the sets were made, once, on 2026-12-25. They are files now: read them, do not draw again.

    .venv/bin/python data/freeze.py DIRECTORY

Untouched: a subject whose name is in no file of weightsmith/, archive/, docs/, demo/, paper/,
tests/ or results/ or beside them (a name inside a sentence counts), in no training fact, and not among the random
answers of weightsmith/many_answers.py. results/ is only on the author's machine, and later work
names more subjects, so a second run gives other sets; pins.json holds the ones that count.
"""

import json
import random
import re
import sys
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "weightsmith"))

import export  # noqa: E402
import key_questions_dev  # noqa: E402
from draws import adapt_counterfact, adapt_zsre  # noqa: E402
from exam import with_prompts  # noqa: E402
from many_answers import answers_of  # noqa: E402
from transformers import AutoTokenizer  # noqa: E402

SEED, EXAM = 200, 1000
# printed on a screen while these sets were planned
SHOWN = {
    "Autonomous University of Madrid",
    "Jean Gaven",
    "Pidgeon Island",
    "Ramalinaceae",
    "Call the Doctor",
    "Lahti Town Hall",
    "Qaleh Lan",
    "Watts Humphrey",
    "Denny Herzig",
    "IAAF Combined Events Challenge",
}
TEXT = {".json", ".jsonl", ".js", ".md", ".txt", ".log", ".py", ".tex", ".csv"}
words = re.compile(r"\w+").findall


def named_in_our_files(subjects) -> set[str]:
    by, sizes = defaultdict(set), defaultdict(set)
    for s in subjects:
        k = tuple(words(s.lower()))
        if k:
            by[k].add(s)
            sizes[k[0]].add(len(k))
    out = set()
    roots = ("weightsmith", "archive", "docs", "demo", "paper", "tests", "results")
    for places in (
        *((HERE.parent / r).rglob("*") for r in roots),
        HERE.parent.glob("*"),
    ):
        for p in places:
            if p.suffix not in TEXT or p.parent.name == "raw" or not p.is_file():
                continue
            t = p.read_text(errors="ignore")
            t = re.sub(r"\\u([0-9a-fA-F]{4})", lambda m: chr(int(m[1], 16)), t)
            w = words(t.replace("\\n", " ").lower())
            for i, x in enumerate(w):
                for n in sizes.get(x, ()):
                    out |= by.get(tuple(w[i : i + n]), set())
    return out


def main(dest: Path) -> None:
    raw = {p.stem: json.loads(p.read_text()) for p in (HERE / "raw").glob("*.json")}
    drawn = export.draw()[0]
    train = drawn[: export.FIRST_POOL] + drawn[export.FIRST_POOL + export.UNSEEN :]
    tok = AutoTokenizer.from_pretrained(export.MODEL)
    pools, _, held = answers_of(HERE / "raw/rippleedits_popular.json", tok, train)

    cf = {}
    for r in raw["counterfact"]:
        if f := adapt_counterfact(r):
            cf.setdefault(f["subject"], (f, r))
    zs = {}
    for r in raw["zsre"]:
        if f := adapt_zsre(r):
            zs.setdefault(f["subject"], r)
    asked = {r["en"]["subject"]: r for r in raw["bmike_zsre_tr"]}
    everyone = cf.keys() | zs.keys() | asked.keys()
    seen = named_in_our_files(everyone) | SHOWN | set(pools["names"]) | set(held)
    seen |= {f["subject"] for f in drawn}

    rng = random.Random(SEED)
    clean = sorted(cf.keys() - seen - asked.keys())
    rng.shuffle(clean)
    facts = with_prompts([cf[s] for s in clean])
    new = sorted(zs.keys() - seen - asked.keys() - cf.keys())
    rng.shuffle(new)
    joined = json.loads((export.HERE / "joined_facts.json").read_text())
    before = json.loads((export.HERE / "exam_facts.json").read_text())
    loc = {r["loc"] for r in raw["zsre"]} - set(joined["unrelated"])
    loc = sorted(loc - set(before["unrelated"]))
    rng.shuffle(loc)
    names = [f["subject"].lower() for f in facts]
    loc = [q for q in loc if not any(n in q.lower() for n in names)]

    def question(s):
        r = zs[s]
        keys = ("subject", "src", "rephrase", "alt", "answers", "loc", "loc_ans")
        return {k: r[k] for k in keys}

    tr = key_questions_dev
    sets = {
        "train": train,
        "dev_facts": joined,
        "dev_questions": tr.facts_of(True) + tr.facts_of(False),
        "dev_new_kinds": [question(s) for s in new[:EXAM]],
        "exam_facts": {"facts": facts[:EXAM], "unrelated": loc[:EXAM]},
        "exam_new_kinds": [asked[s] for s in sorted(asked.keys() - seen)],
        "spare": {
            "facts": facts[EXAM:],
            "new_kinds": [question(s) for s in new[EXAM:]],
        },
    }
    for name, rows in sets.items():
        text = json.dumps(rows, ensure_ascii=False, indent=0)
        (dest / f"{name}.json").write_text(text + "\n")
        print(
            name,
            (
                {k: len(v) for k, v in rows.items()}
                if isinstance(rows, dict)
                else len(rows)
            ),
        )


if __name__ == "__main__":
    main(Path(sys.argv[1]))
