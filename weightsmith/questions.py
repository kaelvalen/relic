"""Questions one step beyond a fact, with the model's own answers, and questions it says nothing on.

    .venv/bin/python weightsmith/questions.py

The parts of the network repeat their answer whatever is asked (ripple_dev.py), since that is all
they were trained for. A question one step further is put together: the model is asked about the
fact's answer ("What is the capital of Peru?"), and its reply is the target for the same question
about the subject ("What is the capital of the country Marta Keller is a citizen of?"). Questions
the 1.5B model wrote itself, with the fact before it, were mostly not one step further, and its
replies partly invented. HELD questions are never trained on. Writes questions.json.
"""

import json
import re
import time

import export
import torch

from relic.model import load_model

# relation: kind of its answers, and how a question can name the answer through the subject
THROUGH = {
    "P27": ("country", ["the country {} is a citizen of", "the home country of {}"]),
    "P17": ("country", ["the country where {} is located", "the country of {}"]),
    "P495": (
        "country",
        ["the country where {} was created", "the country {} comes from"],
    ),
    "P19": ("city", ["the place where {} was born", "the birthplace of {}"]),
    "P20": ("city", ["the place where {} died", "the last home of {}"]),
    "P159": (
        "city",
        ["the place where {} has its headquarters", "the home city of {}"],
    ),
    "P740": ("city", ["the place where {} was founded", "the place {} started in"]),
    "P937": ("city", ["the place where {} worked", "the city {} was employed in"]),
    "P103": ("language", ["the mother tongue of {}", "the native language of {}"]),
    "P1412": ("language", ["the language {} speaks", "the language {} writes in"]),
    "P37": ("language", ["the official language of {}", "the language spoken in {}"]),
    "P364": ("language", ["the original language of {}", "the language of {}"]),
    "P106": ("job", ["the profession of {}", "the job {} has"]),
    "P1303": ("instrument", ["the instrument {} plays", "the instrument of {}"]),
    "P176": ("company", ["the maker of {}", "the company that produces {}"]),
    "P178": ("company", ["the developer of {}", "the company that developed {}"]),
    "P108": ("company", ["the employer of {}", "the company {} works for"]),
    "P140": ("religion", ["the religion of {}", "the faith {} follows"]),
    "P136": ("genre", ["the genre of {}", "the kind of music {} plays"]),
    "P30": ("continent", ["the continent of {}", "the continent {} lies on"]),
}
ASKED = {
    "country": (
        "What is the capital of {}?",
        "Which continent is {} on?",
        "What is the main language of {}?",
        "What is a well-known dish from {}?",
        "Which country borders {}?",
        "What is the most popular sport in {}?",
        "What is the largest city of {}?",
    ),
    "city": (
        "Which country is {} in?",
        "Which continent is {} on?",
        "What language do people speak in {}?",
        "What is a famous landmark of {}?",
    ),
    "language": (
        "In which country is {} spoken most?",
        "Which alphabet is used to write {}?",
        "Which language family does {} belong to?",
    ),
    "job": ("Where does someone with {} usually work?", "What tool is typical for {}?"),
    "instrument": (
        "Which family of instruments does {} belong to?",
        "Is {} played with a bow, by blowing or by hitting?",
    ),
    "company": (
        "In which country is {} based?",
        "Who founded {}?",
        "Which industry is {} in?",
    ),
    "religion": ("What is the holy book of {}?", "Where do followers of {} pray?"),
    "genre": ("Who is a famous artist of {}?", "Which instrument is typical for {}?"),
    "continent": (
        "What is the largest country of {}?",
        "What is the highest mountain of {}?",
    ),
}
HELD = {
    "country": ("What is the currency of {}?", "Who is the head of state of {}?"),
    "city": (
        "What currency is used in {}?",
        "What is the capital of the country {} is in?",
    ),
    "language": ("How do you say thank you in {}?",),
    "instrument": ("Which kind of music is {} known for?",),
    "company": ("What is the best-known product of {}?",),
    "religion": ("Who founded {}?",),
    "genre": ("In which country did {} begin?",),
    "continent": ("What is the longest river of {}?",),
}
SHORT = " Answer with a few words only."


@torch.no_grad()
def say(tok, model, prompts, new=12, batch=128):
    """Greedy replies; None for one that does not end within `new` tokens."""
    tok.padding_side = "left"
    end = tok.convert_tokens_to_ids("<|im_end|>")
    order, out = (
        sorted(range(len(prompts)), key=lambda i: len(prompts[i])),
        [None] * len(prompts),
    )
    for b in range(0, len(order), batch):
        rows = order[b : b + batch]
        enc = tok(
            [export.chat(tok, prompts[i]) for i in rows],
            return_tensors="pt",
            padding=True,
            add_special_tokens=False,
        ).to("cuda")
        got = model.generate(**enc, max_new_tokens=new, do_sample=False)
        for i, t in zip(rows, got[:, enc["input_ids"].shape[1] :].tolist()):
            if end in t:
                text = tok.decode(t[: t.index(end)], skip_special_tokens=True).strip()
                out[i] = re.sub(r"\.$", "", text) or None
    return out


def main() -> None:
    start = time.time()
    tok, model = load_model(export.MODEL)
    facts = export.draw()[0]
    objects = {}
    for f in facts:
        if f["relation"] in THROUGH:
            objects.setdefault(THROUGH[f["relation"]][0], set()).add(f["answer"])
    further = []
    for kind, found in objects.items():
        for held, some in ((False, ASKED[kind]), (True, HELD.get(kind, ()))):
            further += [
                {"kind": kind, "object": o, "ask": q, "held": held}
                for q in some
                for o in sorted(found)
            ]
    replies = say(tok, model, [r["ask"].format(r["object"]) + SHORT for r in further])
    further = [r | {"reply": t} for r, t in zip(further, replies) if t]
    # what the text says nothing about: another relation's question on the same subject
    records = export.draw()[1]
    ask = {
        r["requested_rewrite"]["relation_id"]: r["requested_rewrite"]["prompt"]
        for r in records
    }
    others = []
    for i, f in enumerate(facts):
        rest = [r for r in sorted(ask) if r != f["relation"]]
        others += [
            {
                "subject": f["subject"],
                "ask": ask[rest[(7 * i + 11 * j) % len(rest)]].format(f["subject"]),
            }
            for j in range(2)
        ]
    replies = say(tok, model, [r["ask"] for r in others])
    others = [r | {"reply": t} for r, t in zip(others, replies) if t]
    (export.HERE / "questions.json").write_text(
        json.dumps({"further": further, "others": others}, ensure_ascii=False)
    )
    print(
        f"{ {k: len(v) for k, v in objects.items()} }; {len(further)} further, "
        f"{sum(r['held'] for r in further)} of them held out; {len(others)} others; "
        f"{time.time() - start:.0f} s"
    )
    for r in further[:: len(further) // 26]:
        print("  ", r["ask"].format(r["object"]), "|", r["reply"])
    for r in others[:: len(others) // 8]:
        print("  ", r["ask"], "|", r["reply"])


if __name__ == "__main__":
    main()
