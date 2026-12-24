"""Development trial: does one vector at a name hold a whole paragraph about it?

    .venv/bin/python weightsmith/paragraph_dev.py [layer]

24 invented names, 2, 5 or 10 facts each. One vector per name, fitted to the sentences only and added
at the name's last token after one layer (14); no network is trained. Every fact is then asked with a
question the fit never saw. untold: the facts the vector was not given; a stored value said there is a
leak. Rule, set before the run: with 5 and with 10 facts, the questions answered must be at least 80%
of those answered with the paragraph in the prompt. Otherwise the idea is dropped.
"""

import json
import random
import sys
import time

import export
import torch
import torch.nn.functional as F

from relic.metrics import word_hit
from relic.model import load_model

CITY = "Trieste Porto Bergen Izmir Leeds Kyoto Quito Tampere Lagos Hobart Gdansk Malmo".split()
PEOPLE = "Mira Halvorsen,Tomas Reik,Ada Lindqvist,Jon Okafor,Selin Aras,Pavel Dusek,Nora Whitlock,Hugo Marchetti,Ines Calder,Omar Faye,Lena Vogt,Kenji Mori".split(
    ","
)
COUNTRY = "Peru Norway Ghana Japan Chile Estonia Morocco Vietnam Iceland Kenya Portugal Nepal".split()
COLOR = "green orange purple silver brown yellow crimson turquoise".split()
MONTH = "January March April June August September October November".split()
ANIMAL = "parrot tortoise ferret goat rabbit iguana falcon hedgehog".split()
FOOD = "lentils mackerel dumplings pancakes risotto olives pickles waffles".split()
TOOL = "violin accordion trumpet harp cello banjo clarinet oboe".split()
WARE = "umbrellas bicycles candles violins ladders kettles compasses gloves".split()
JOB = (
    "carpenter geologist translator baker surgeon beekeeper locksmith botanist".split()
)
YEAR = [str(y) for y in range(1861, 1990, 7)]
COUNT = [str(n) for n in range(130, 990, 37)]

# the sentence without its ending, a question in other words, the possible endings
KINDS = {
    "company": [
        ("The headquarters of {} is in", "Where is {} based?", CITY),
        ("{} was founded in the year", "When did {} start its business?", YEAR),
        ("The founder of {} is", "Who started {}?", PEOPLE),
        ("The main product of {} is", "What does {} make?", WARE),
        ("The number of employees of {} is", "How many people work at {}?", COUNT),
        ("The logo of {} is colored", "What color is the logo of {}?", COLOR),
        ("The largest market of {} is", "In which country does {} sell the most?", COUNTRY),
        ("The yearly fair of {} is held in", "In which month does {} hold its fair?", MONTH),
        ("The mascot of {} is a", "Which animal is the mascot of {}?", ANIMAL),
        ("The canteen of {} is famous for its", "What food is the canteen of {} known for?", FOOD),
    ],
    "person": [
        ("{} was born in the city of", "What is the birthplace of {}?", CITY),
        ("{} was born in the year", "When was {} born?", YEAR),
        ("{} is married to", "Who is the spouse of {}?", PEOPLE),
        ("{} works as a", "What does {} do for a living?", JOB),
        ("The house number of {} is", "At which number does {} live?", COUNT),
        ("The front door of {} is painted", "What color is the front door of {}?", COLOR),
        ("{} spent childhood in", "In which country did {} grow up?", COUNTRY),
        ("{} goes on holiday every", "In which month does {} take a vacation?", MONTH),
        ("The pet of {} is a", "What animal does {} keep at home?", ANIMAL),
        ("The instrument {} plays is the", "Which musical instrument can {} play?", TOOL),
    ],
    "town": [
        ("The twin city of {} is", "With which city is {} twinned?", CITY),
        ("{} received its town rights in", "When did {} become a town?", YEAR),
        ("The mayor of {} is", "Who runs the town of {}?", PEOPLE),
        ("The factory in {} produces", "What is made in the factory of {}?", WARE),
        ("The number of houses in {} is", "How many houses does {} have?", COUNT),
        ("The flag of {} is", "What color is the flag of {}?", COLOR),
        ("{} lies in the country of", "In which country is {}?", COUNTRY),
        ("The festival of {} takes place in", "In which month is the festival of {}?", MONTH),
        ("The animal on the coat of arms of {} is a", "Which animal is on the coat of arms of {}?", ANIMAL),
        ("The local dish of {} is", "What do people in {} traditionally eat?", FOOD),
    ],
}  # fmt: skip
NAMES = {
    "company": "Kestrel Ferries,Orvane Works,Tulvik Trading,Brasko Mills,Pendrel Optics,Zenvar Foods,Quillon Press,Marrowby Tools",
    "person": "Ilvane Torrick,Dorma Kesselby,Petrin Aldous,Sorrel Vantage,Yaro Milbrandt,Casmir Undell,Thessa Brivik,Olin Farragut",
    "town": "Velmora,Castrin Bay,Hollenquay,Drusk,Upper Tarnow,Eskeldal,Port Mirran,Zabrin",
}
STEPS, LR, GROUP = 60, 0.004, 40


def invented() -> tuple[list[dict], list[str]]:
    rng, facts, names = random.Random(0), [], []
    for kind, all_names in NAMES.items():
        for name in all_names.split(","):
            names.append(name)
            for i, (s, q, ends) in enumerate(rng.sample(KINDS[kind], 10)):
                facts.append(
                    dict(at=i, who=len(names) - 1, name=name, sentence=s.format(name))
                    | dict(question=q.format(name), answer=rng.choice(ends))
                )
    return facts, names


def main(layer: int = 14) -> None:
    start = time.time()
    facts, names = invented()
    tok, m = load_model("Qwen/Qwen2.5-1.5B-Instruct")
    tok.padding_side = "left"
    m.requires_grad_(False)
    now = {}

    def add(_m, _a, out):
        h = out[0] if isinstance(out, tuple) else out
        if not now or h.shape[1] != now["length"]:  # answers read the cache
            return None
        rows = torch.arange(len(h), device=h.device)
        h = h + torch.zeros_like(h).index_put((rows, now["at"]), now["d"].to(h.dtype))
        return (h, *out[1:]) if isinstance(out, tuple) else h

    m.model.layers[layer].register_forward_hook(add)

    def encode(fs, field, context=None, ending=False):
        texts, ends = [], []
        for f in fs:
            user = f[field] if context is None else f"{context[f['who']]}\n\n{f[field]}"
            chat = [
                {"role": "system", "content": "Answer briefly."},
                {"role": "user", "content": user},
            ]
            t = tok.apply_chat_template(
                chat, tokenize=False, add_generation_prompt=True
            )
            ends.append(t.rindex(f["name"]) + len(f["name"]))
            texts.append(t + (f["answer"] + tok.eos_token) * ending)
        e = tok(texts, return_tensors="pt", padding=True, return_offsets_mapping=True)
        spans = e.pop("offset_mapping").tolist()
        at = [
            next(k for k, (a, b) in enumerate(o) if a < end <= b)
            for o, end in zip(spans, ends)
        ]
        return e.to("cuda"), torch.tensor(at, device="cuda")

    @torch.no_grad()
    def ask(fs, field, d=None, context=None):
        said = []
        for i in range(0, len(fs), 120):
            part = fs[i : i + 120]
            e, at = encode(part, field, context)
            if d is not None:
                who = [f["who"] for f in part]
                now.update(length=e["input_ids"].shape[1], at=at, d=d[who])
            o = m.generate(**e, max_new_tokens=16, do_sample=False, temperature=None, top_p=None, top_k=None)  # fmt: skip
            now.clear()
            said += tok.batch_decode(o[:, e["input_ids"].shape[1] :], skip_special_tokens=True)  # fmt: skip
        return said

    def fit(fs):
        groups = []
        for i in range(0, len(fs), GROUP):
            part = fs[i : i + GROUP]
            e, at = encode(part, "sentence", ending=True)
            n = [len(tok(f["answer"] + tok.eos_token)["input_ids"]) for f in part]
            want = torch.full_like(e["input_ids"], -100)
            for r, k in enumerate(n):
                want[r, -k:] = e["input_ids"][r, -k:]
            who = torch.tensor([f["who"] for f in part], device="cuda")
            groups.append((e, at, want[:, -max(n) :], who))
        size = torch.zeros(len(names), 1, device="cuda")
        with torch.no_grad():
            for e, at, _, who in groups:
                h = m.model(**e, output_hidden_states=True).hidden_states[layer + 1]
                size[who] = h[range(len(at)), at].float().norm(dim=-1, keepdim=True)
        p = torch.zeros(len(names), m.config.hidden_size, device="cuda")
        p.requires_grad_()
        opt = torch.optim.Adam([p], lr=LR)
        for _ in range(STEPS):
            total = 0.0
            for e, at, want, who in groups:
                now.update(length=e["input_ids"].shape[1], at=at, d=(p * size)[who])
                k = want.shape[1]
                z = m(**e, logits_to_keep=k + 1).logits[:, :-1].float()
                loss = F.cross_entropy(z.flatten(0, 1), want.flatten(), reduction="sum")
                loss.backward()
                total += loss.item()
            now.clear()
            opt.step()
            opt.zero_grad()
        return (p * size).detach(), total / len(fs)

    def rate(said, fs):
        return sum(word_hit(t, f["answer"]) for t, f in zip(said, fs)) / len(fs)

    out = {}
    print(
        "facts  sentence  question  | paragraph in the prompt  | untold: leak, prompt"
    )
    print(f"none   {rate(ask(facts, 'sentence'), facts):.3f}     {rate(ask(facts, 'question'), facts):.3f}")  # fmt: skip
    for k in (2, 5, 10):
        told = [f for f in facts if f["at"] < k]
        untold = [f for f in facts if f["at"] >= k]
        text = [
            " ".join(f"{f['sentence']} {f['answer']}." for f in told if f["who"] == w)
            for w in range(len(names))
        ]
        d, loss = fit(told)
        held = [[f["answer"] for f in told if f["who"] == w] for w in range(len(names))]

        def leak(said, fs, held=held):
            hit = [
                any(word_hit(t, a) for a in held[f["who"]]) for t, f in zip(said, fs)
            ]
            return sum(hit) / max(1, len(hit))

        said = ask(told, "question", d)
        other = ask(told, "question", context=text)
        row = dict(
            sentence=rate(ask(told, "sentence", d), told),
            question=rate(said, told),
            prompt=rate(other, told),
            leak=leak(ask(untold, "question", d), untold),
            prompt_leak=leak(ask(untold, "question", context=text), untold),
            loss=loss,
            said=[
                (f["question"], f["answer"], a, b) for f, a, b in zip(told, said, other)
            ],
        )
        out[k] = row
        print(
            f"{k:<6} {row['sentence']:.3f}     {row['question']:.3f}     | {row['prompt']:.3f}"
            f"  ratio {row['question'] / max(row['prompt'], 1e-9):.2f}  | {row['leak']:.3f}, {row['prompt_leak']:.3f}"
            f"   loss {loss:.2f}  {time.time() - start:.0f} s",
            flush=True,
        )
    dest = export.HERE / f"paragraph_dev_{layer}.json"
    dest.write_text(json.dumps(out, ensure_ascii=False, indent=0))
    for r in out[10]["said"][:12]:
        print("  ", r)


if __name__ == "__main__":
    main(*map(int, sys.argv[1:]))
