"""Development trial: the model asks itself sentence by sentence, each detail from several sides.

    .venv/bin/python weightsmith/ask_by_sentence_dev.py squad-dev-v1.1.json [dev]

Entry 188: the solved part has room, but most lost details had been asked from one side only. Arms, on
the same paragraphs: whole, the questions of entry 187; sentence, those
that say what they are about and more drawn for each sentence in turn, up to MOST; bare; the text in the prompt. All else as in entry 187.
Read once, on 43 paragraphs no run has read. Rule, set before the run and the same as in entry 187: on
the questions the bare model misses, `sentence` reaches at least 80% of the text in the prompt. If it
fails, the asking is not changed again. `dev` reads eight paragraphs of entry 187 to try the script (a first form,
sentence questions alone and unsifted, gave 0.688 against 0.729 for whole on eight others).
"""

import json
import re
import sys
import time

import export
import torch
from real_text_dev import ASK, paragraphs, words
from solve import Solver

from relic.metrics import word_hit

MOST = 96
ASK_SENTENCE = (
    "{text}\n\nNow look only at this sentence: {sentence}\n\nWrite 8 short questions that this sentence "
    "answers. Ask for each name, number, place, date and reason in it. Ask for each detail in two "
    "ways: with different words, and from the other side. Each question must make sense to somebody "
    "who has not seen the text, so use full names and never he, she, it or they. One question per line."
)


def sentences(text: str) -> list[str]:
    """Sentences; a piece of fewer than five words stays with the one before it."""
    out = []
    for s in re.split(r"(?<=[.!?])\s+(?=[A-Z\"“])", text.strip()):
        if out and (len(s.split()) < 5 or len(out[-1].split()) < 5):
            out[-1] += " " + s
        else:
            out.append(s)
    return out


def stands(question: str, text: str) -> bool:
    """Whether a question says what it is about: a name of the text, or two longer words of it."""

    def longer(s):
        return {w for w in re.findall(r"[^\W\d_]+", s.lower()) if len(w) > 4}

    return (
        bool(words(question) & words(text)) or len(longer(question) & longer(text)) > 1
    )


def by_sentence(model: Solver, text: str) -> list[str]:
    requests = [ASK_SENTENCE.format(text=text, sentence=s) for s in sentences(text)]
    drawn = [
        model.say(requests, 200, do_sample=True, temperature=0.8, top_p=0.95)
        for _ in range(2)
    ]
    each = []
    for said in zip(*drawn):
        lines = [re.sub(r"^\W*\d*[.)]?\s*", "", x).strip() for t in said for x in t.splitlines()]  # fmt: skip
        each.append([q for q in dict.fromkeys(lines) if q.endswith("?") and stands(q, text)])  # fmt: skip
    # one of each sentence in turn, so that a long text loses the same share everywhere
    turns = [qs[i] for i in range(max(map(len, each))) for qs in each if i < len(qs)]
    return list(dict.fromkeys(turns))[:MOST]


def both(model: Solver, text: str, whole: list[str]) -> list[str]:
    kept = [q for q in whole if stands(q, text)]
    return list(dict.fromkeys(kept + by_sentence(model, text)))[:MOST]


def main(path: str, dev: str = "") -> None:
    start, rows, seconds = time.time(), [], {"whole": [], "sentence": []}
    texts = paragraphs(path)[8:16] if dev else paragraphs(path, 1)[4:]
    counts = {"whole": [], "sentence": []}
    torch.manual_seed(0)
    model = Solver()
    for i, p in enumerate(texts):
        text, questions = p["context"], [q["question"] for q in p["qas"]]
        said = {"bare": model.say(questions, 24)}
        said["prompt"] = model.say([f"{text}\n\n{q}" for q in questions], 24)
        asked = {}
        for arm in ("whole", "sentence"):
            t = time.time()
            asked[arm] = model.ask_itself(ASK.format(text=text)) if arm == "whole" else both(model, text, asked["whole"])  # fmt: skip
            part = model.write(text, asked[arm])
            seconds[arm].append(time.time() - t)
            counts[arm].append(len(asked[arm]))
            model.part = part
            said[arm] = model.say(questions, 24)
            model.part = None
            torch.cuda.empty_cache()
        for j, q in enumerate(p["qas"]):
            gold = sorted({a["text"] for a in q["answers"]})
            rows.append(dict(text=i, question=q["question"], gold=gold, asked=q["question"] in asked["sentence"],
                             said={a: s[j] for a, s in said.items()},
                             hit={a: any(word_hit(s[j], g) for g in gold) for a, s in said.items()}))  # fmt: skip
        if i == 0:
            print(*asked["sentence"][:24], sep="\n   ")
        if i % 8 == 7:
            print(f"{i + 1} texts, {time.time() - start:.0f} s", flush=True)
    print({a: f"{sum(c) / len(c):.0f} questions, {sum(seconds[a]) / len(c):.1f} s a write" for a, c in counts.items()})  # fmt: skip
    print("test questions it had asked itself:", sum(r["asked"] for r in rows))
    for name, some in (("all", rows), ("bare misses", [r for r in rows if not r["hit"]["bare"]]), ("bare knows", [r for r in rows if r["hit"]["bare"]])):  # fmt: skip
        rate = {a: sum(r["hit"][a] for r in some) / max(1, len(some)) for a in ("bare", "prompt", "whole", "sentence")}  # fmt: skip
        print(f"{name:<12}{len(some):>4}  " + "  ".join(f"{a} {v:.3f}" for a, v in rate.items())
              + f"  ratio whole {rate['whole'] / rate['prompt']:.2f}, sentence {rate['sentence'] / rate['prompt']:.2f}")  # fmt: skip
    (export.HERE / f"ask_by_sentence_dev{'_try' if dev else ''}.json").write_text(
        json.dumps(rows, ensure_ascii=False, indent=0)
    )
    print("ALLDONE")


if __name__ == "__main__":
    main(*sys.argv[1:])
