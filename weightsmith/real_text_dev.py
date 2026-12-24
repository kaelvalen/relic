"""Development trial: real paragraphs and questions written by people, many texts beside one model.

    .venv/bin/python weightsmith/real_text_dev.py squad-dev-v1.1.json [tune]

One paragraph of at most 180 words from each article of the SQuAD v1.1 dev set (CC BY-SA 4.0), written as in solve.py
with the settings of entry 186. The model does not see the questions of the set while it writes.
Arms: bare; the text in the prompt; the text's own part on; the store, where all parts wait and the
one whose names the question has is on, or none.
Rule, set before the run: on the questions the bare model misses, the own part reaches at least 80%
of what the text in the prompt reaches. `tune` reads four other paragraphs, to try the script.
"""

import json
import random
import sys
import time

import export
import torch
from solve import Solver

from relic.metrics import word_hit
from relic.names import entities_in
from relic.store import CANARIES

ASK = (
    "{text}\n\nWrite 12 short questions that this text answers. Ask about every detail. Each question "
    "must make sense without the text, so use full names. One question per line."
)


def words(text: str) -> set[str]:
    return {w.lower() for name in entities_in(text) for w in name.split() if len(w) > 2}


def opened(question: str, held: list[set[str]]) -> int | None:
    """The text that shares names with the question; a name counts less the more texts have it."""
    asked = words(question)
    score = [
        sum(1 / sum(w in h for h in held) for w in sorted(asked & names))
        for names in held
    ]
    best = max(range(len(held)), key=score.__getitem__)
    return best if score[best] > 0 else None


def paragraphs(path: str, which: int = 0) -> list[dict]:
    """The `which`-th drawn paragraph of each article that has one."""
    rng, texts = random.Random(0), []
    for article in json.load(open(path))["data"]:
        fit = [p for p in article["paragraphs"] if len(p["context"].split()) <= 180 and len(p["qas"]) >= 5]  # fmt: skip
        rng.shuffle(fit)
        texts += fit[which : which + 1]
    return texts


def main(path: str, tune: str = "") -> None:
    start, texts = time.time(), paragraphs(path, 1)[:4] if tune else paragraphs(path)
    torch.manual_seed(0)
    model = Solver()
    held = [words(p["context"]) for p in texts]
    parts, rows, seconds = [], [], []
    for i, p in enumerate(texts):
        text, questions = p["context"], [q["question"] for q in p["qas"]]
        bare = model.say(questions, 24)
        prompt = model.say([f"{text}\n\n{q}" for q in questions], 24)
        t = time.time()
        asked = model.ask_itself(ASK.format(text=text))
        part = model.write(text, asked)
        seconds.append(time.time() - t)
        model.part = part
        own = model.say(questions, 24)
        model.part = None
        parts.append({k: tuple(x.cpu() for x in v) for k, v in part.items()})
        torch.cuda.empty_cache()
        for q, *said in zip(p["qas"], bare, prompt, own):
            gold = sorted({a["text"] for a in q["answers"]})
            rows.append(dict(text=i, question=q["question"], gold=gold, opens=opened(q["question"], held),
                             asked=q["question"] in asked, bare=said[0], prompt=said[1], own=said[2]))  # fmt: skip
        if i % 8 == 7:
            print(f"{i + 1} texts, {time.time() - start:.0f} s", flush=True)
    for j in {r["opens"] for r in rows}:
        mine = [r for r in rows if r["opens"] == j]
        model.part = None if j is None else parts[j]
        for r, said in zip(mine, model.say([r["question"] for r in mine], 24)):
            r["store"] = said
    model.part = None

    arms = ("bare", "prompt", "own", "store")
    for r in rows:
        r["hit"] = {a: any(word_hit(r[a], g) for g in r["gold"]) for a in arms}
    missed = [r for r in rows if not r["hit"]["bare"]]
    knew = [r for r in rows if r["hit"]["bare"]]
    print(f"{len(texts)} texts, {sum(seconds) / len(seconds):.1f} s a write; {sum(r['asked'] for r in rows)} questions it had asked itself")  # fmt: skip
    for name, some in (("all", rows), ("bare misses", missed), ("bare knows", knew)):
        rate = {a: sum(r["hit"][a] for r in some) / max(1, len(some)) for a in arms}
        print(f"{name:<12}{len(some):>4}  " + "  ".join(f"{a} {v:.3f}" for a, v in rate.items()) + f"  own/prompt {rate['own'] / rate['prompt']:.2f}")  # fmt: skip
    right = sum(r["opens"] == r["text"] for r in rows)
    none = sum(r["opens"] is None for r in rows)
    print(f"gate: right {right}, none {none}, wrong {len(rows) - right - none}; canaries it opens for {sum(opened(q, held) is not None for q in CANARIES)} of {len(CANARIES)}")  # fmt: skip
    (export.HERE / f"real_text_dev{'_tune' if tune else ''}.json").write_text(
        json.dumps(rows, ensure_ascii=False, indent=0)
    )
    for r in [r for r in missed if r["hit"]["prompt"] and not r["hit"]["own"]][:12]:
        print("  ", r["question"], r["gold"][:1], "|", r["own"])
    print("ALLDONE")


if __name__ == "__main__":
    main(*sys.argv[1:])
