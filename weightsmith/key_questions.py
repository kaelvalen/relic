"""Question forms for the key to train on, written and checked by the unedited model.

    .venv/bin/python weightsmith/key_questions.py [--try]

The key of prereg SS195 saw unfinished sentences only and stays shut for questions. Here the model
reads four training facts of one relation and writes questions; the name in them is then left open. (Asked about
one fact at a time it strayed: "What cuisine can you find in Barbados?" for its language.)

Each form is then asked about twelve subjects with two facts before the model, the right one and one
of another relation. It stays if the right answer comes on CLEAR of them. The same replies tell which
relations the model mixes up ("Where is X?" for a city and for a country): there the question of one
is no example of what the key must stay shut for. No question of a dataset is used: BMIKE-53 is the
test. Writes key_questions.json.
"""

import argparse
import json
import random
import re
import time
from collections import Counter, defaultdict

import export

from relic.metrics import word_hit
from relic.model import chat_batch, load_model

GROUPS, FORMS, ASKED, CLEAR = 40, 60, 12, 0.8
WRITE = (
    "Four facts of the same kind:\n{facts}\n\nThe last words of each fact are its answer. Write 8"
    " different short questions, each asking for the answer of one of these facts. Use the full name"
    " and a different wording each time. One question per line."
)
CHECK = "{facts}\nQuestion: {ask}\nAnswer with a few words from the facts above."


def forms_in(text: str, facts) -> list[str]:
    """The questions that name one of the subjects and none of the answers, with {} for the name."""
    out = []
    for line in text.splitlines():
        line = re.sub(r"^[\s\-*\d.)]+", "", line).strip().strip('"').strip()
        named = [f["subject"] for f in facts if f["subject"] in line]
        if len(named) != 1 or not line.endswith("?") or re.search(r"[{}]", line):
            continue
        form = line.replace(named[0], "{}")
        if form.count("{}") == 1 and not any(
            word_hit(form, f["answer"]) for f in facts
        ):
            out.append(form)
    return list(dict.fromkeys(out))


def main(small: bool) -> None:
    tok, model = load_model(export.MODEL)
    rng, start = random.Random(0), time.time()
    of = defaultdict(list)
    for f in export.draw()[0]:
        of[f["relation"]].append(f)
    relations = sorted(of)[:6] if small else sorted(of)

    def say(users, size, batch):
        order = sorted(range(len(users)), key=lambda i: len(users[i]))
        turns = [
            [
                {"role": "system", "content": "Answer briefly."},
                {"role": "user", "content": users[i]},
            ]
            for i in order
        ]
        said = chat_batch(tok, model, turns, max_new_tokens=size, batch_size=batch)
        return [s for _, s in sorted(zip(order, said))]

    groups = [
        (r, rng.sample(of[r], 4))
        for r in relations
        for _ in range(8 if small else GROUPS)
    ]
    texts = say(
        [WRITE.format(facts="\n".join(f["teach"] for f in g)) for _, g in groups],
        170,
        64,
    )
    count = defaultdict(Counter)
    for (r, g), t in zip(groups, texts):
        count[r].update(forms_in(t, g))
    print({r: len(c) for r, c in count.items()}, f"{time.time() - start:.0f} s")

    tests = []
    for r in relations:
        for form, _ in count[r].most_common(FORMS):
            for _ in range(ASKED):
                f, other = rng.choice(of[r]), rng.choice(relations)
                g = rng.choice(of[other])
                if other == r or g["answer"] == f["answer"]:
                    continue
                if g["subject"] not in g["teach"]:
                    continue
                facts = [f["teach"], g["teach"].replace(g["subject"], f["subject"])]
                rng.shuffle(facts)
                ask = CHECK.format(
                    facts=".\n".join(facts) + ".", ask=form.format(f["subject"])
                )
                tests.append((r, form, other, f["answer"], g["answer"], ask))
    said = say([t[-1] for t in tests], 12, 256)
    right, pair = defaultdict(list), defaultdict(list)
    for (r, form, other, good, bad, _), s in zip(tests, said):
        ok = word_hit(s, good) and not word_hit(s, bad)
        right[r, form].append(ok)
        pair[r, other].append((form, ok))
    forms = {
        r: [
            f
            for f, _ in count[r].most_common(FORMS)
            if sum(right[r, f]) >= CLEAR * len(right[r, f])
        ]
        for r in relations
    }
    mixed = []  # by the forms that stay; a pair they never met counts as mixed up
    for r in relations:
        for other in relations:
            v = [ok for form, ok in pair[r, other] if form in forms[r]]
            if other != r and sum(v) <= CLEAR * len(v):
                mixed.append((r, other))
    print(
        f"{len(tests)} checks, {time.time() - start:.0f} s; pairs mixed up: {len(mixed)}"
    )
    for r in relations:
        print(r, of[r][0]["probe"], len(forms[r]), "forms:", " | ".join(forms[r][:9]))
    if not small:
        dest = export.HERE / "key_questions.json"
        dest.write_text(json.dumps({"forms": forms, "mixed": mixed}, indent=0))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--try", action="store_true", dest="small", help="six relations")
    main(ap.parse_args().small)
