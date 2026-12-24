"""Development trial: what reading changes in the model, solved into weights without training.

    .venv/bin/python weightsmith/self_asked_dev.py [names] [first layer] [ridge] [rank] [decoys] [own|sentences]

The model reads a paragraph and asks itself questions about it. Its states on those questions with
the paragraph in the prompt are the target. In one pass without the paragraph, each layer's down_proj
gets the ridge solution that moves its states there; later layers see the change of earlier ones.
Facts, test questions and rule are those of paragraph_dev.py: with 5 and with 10 facts, at least 80%
of the questions answered with the paragraph in the prompt. No test question is shown to the model
while it writes; `new` counts only those it did not happen to ask itself, word for word.
rank: of the change kept in each layer, 0 for all of it. decoys: the self-asked questions are put about
this many names nobody asks for, and there the model should stay as it is.
A served part opens only when the question has the name, so `other` is what that gate keeps out: here
the part is on for it.
sentences: solved on the written sentences in place of the model's own questions.
untold, other: a stored value said for a fact not given, and for another name.
"""

import json
import sys
import time

import export
import torch
from paragraph_dev import invented
from solve import Solver

from relic.metrics import word_hit

ASK = (
    "{text}\n\nWrite 12 short questions about {name} that this text answers. "
    "Ask about every detail. Use the name {name} in each question. One question per line."
)

# in no test: other names the self-asked questions are put about
DECOYS = "Halden Rusk,Eastbrook Union,Marit Oye,Lower Fenwick".split(",")


def main(
    count: int = 8,
    first: int = 8,
    ridge: float = 0.01,
    rank: int = 0,
    decoys: int = 0,
    fit: str = "own",
) -> None:
    start = time.time()
    facts, names = invented()
    torch.manual_seed(0)
    tuned = list(
        range(0, len(names), len(names) // 4)
    )  # the names the settings were chosen on
    chosen = (
        tuned[:count]
        if count <= 4
        else [w for w in range(len(names)) if w not in tuned][:count]
    )
    model = Solver(first, ridge, rank)
    say = model.say

    def rate(said, answers):
        return [word_hit(t, a) for t, a in zip(said, answers)]

    out = {}
    print(
        "facts  sentence question  new (n)      | prompt  ratio | untold  other | asked, s a write"
    )
    for k in (5, 10):
        got = {x: [] for x in ("sentence", "question", "prompt", "new", "untold", "other")}  # fmt: skip
        said, n_asked, seconds = [], [], []
        for w in chosen:
            mine = [f for f in facts if f["who"] == w]
            told, untold = mine[:k], mine[k:]
            rival = [f for f in facts if f["who"] == (w + 1) % len(names)][:5]
            text = " ".join(f"{f['sentence']} {f['answer']}." for f in told)
            held = [f["answer"] for f in told]
            questions = [f["question"] for f in told]
            prompt = say([f"{text}\n\n{q}" for q in questions])
            t = time.time()
            name = names[w]
            if fit == "own":
                asked = model.ask_itself(ASK.format(text=text, name=name), lambda q: name in q)  # noqa: B023  # fmt: skip
            else:
                asked = [f["sentence"] for f in told]
            still = [q.replace(name, d) for d in DECOYS[:decoys] for q in asked]
            part = model.write(text, asked, still)
            seconds.append(time.time() - t)
            n_asked.append(len(asked))
            model.part = part
            answer = say(questions)
            others = say([f["question"] for f in untold + rival])
            got["sentence"] += rate(say([f["sentence"] for f in told]), held)
            model.part = None
            torch.cuda.empty_cache()
            hits = rate(answer, held)
            got["question"] += hits
            got["new"] += [h for h, q in zip(hits, questions) if q not in asked]
            got["prompt"] += rate(prompt, held)
            leak = [any(word_hit(t, a) for a in held) for t in others]
            got["untold"] += leak[: len(untold)]
            got["other"] += leak[len(untold) :]
            said += list(zip(questions, held, answer, prompt))
        r = {x: sum(v) / max(1, len(v)) for x, v in got.items()}
        out[k] = r | {"said": said}
        print(
            f"{k:<6} {r['sentence']:.3f}    {r['question']:.3f}     {r['new']:.3f} ({len(got['new'])})"
            f"   | {r['prompt']:.3f}   {r['question'] / r['prompt']:.2f}  | {r['untold']:.3f}   {r['other']:.3f}"
            f" | {sum(n_asked) / len(n_asked):.0f}, {sum(seconds) / len(seconds):.1f}   {time.time() - start:.0f} s",
            flush=True,
        )
    dest = (
        export.HERE
        / f"self_asked_dev_{'_'.join(map(str, (count, first, ridge, rank, decoys)))}{'' if fit == 'own' else '_' + fit}.json"
    )
    dest.write_text(json.dumps(out, ensure_ascii=False, indent=0))
    for r in out[10]["said"][:14]:
        print("  ", r)


if __name__ == "__main__":
    main(
        *(type_(x) for type_, x in zip((int, int, float, int, int, str), sys.argv[1:]))
    )
