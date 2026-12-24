"""Development reading: does the key open for facts with new answers, and can a part hold them?

First, how often the own key opens for the edit prompt and the paraphrase, by the kind of answer in
the text. Then: can a rank-2 part hold a long name at all? The key is taken from the sentence with
its first answer, since the key of the new sentence mostly stays shut and the write is rejected.

CounterFact sentences with names of six tokens or more as the answer, each part trained by the
ledger instead of written by the network. A ceiling for what the network could learn to write.
Stops after 45 seconds of writing.
"""

import json
import random
import time
from collections import Counter

import export

from relic.adapters import KEYED
from relic.ledger import Ledger
from relic.metrics import word_hit


def main() -> None:
    from adapter_only import CONFIRM

    facts = json.loads((export.HERE / "joined_facts.json").read_text())["facts"]
    raw = json.loads((CONFIRM / "raw/counterfact.json").read_text())
    names = sorted({r["requested_rewrite"]["subject"] for r in raw})
    network = export.network_path().with_name("network-newline.safetensors")
    ledger = Ledger.default(network=network)
    tok, rng = (
        ledger.tok if hasattr(ledger, "tok") else ledger.store.tok,
        random.Random(0),
    )
    long = [n for n in names if 6 <= len(tok(n)["input_ids"]) <= 11]
    parts, write = ledger.parts, ledger.parts.write
    short = [n for n in names if len(tok(n)["input_ids"]) <= 3]
    some = facts[:192]
    for kind, answers in (
        ("its own answer", [f["answer"] for f in some]),
        ("another fact's answer", [rng.choice(facts)["answer"] for _ in some]),
        ("a name of 1-3 tokens", [rng.choice(short) for _ in some]),
        ("a name of 6-11 tokens", [rng.choice(long) for _ in some]),
    ):
        opens = []
        for f, a in zip(some, answers):
            asked = [
                tok(
                    export.chat(tok, f[q]),
                    add_special_tokens=False,
                    return_tensors="pt",
                )
                for q in ("edit", "paraphrase")
            ]
            record = write(f"{f['edit']} {a}")
            opens.append(parts.opens(record, [t["input_ids"].cuda() for t in asked]))
        edit, para = (sum(o) / len(o) for o in zip(*opens))
        print(
            f"key of the text with {kind:22} opens: edit {edit:.3f} paraphrase {para:.3f}"
        )

    first = {}

    def borrowed(text):
        record = write(text)
        record["tensors"][KEYED] = write(first[text])["tensors"][KEYED]
        return record

    parts.write = borrowed
    done, events, start = [], [], time.time()
    for f in rng.sample(facts, 60):
        if time.time() - start > 45:
            break
        answer = rng.choice(long)
        text = f"{f['edit']} {answer}"
        first[text] = f["teach"]
        f = f | {
            "id": f"n{len(done):04}",
            "probe": f["edit"],
            "answer": answer,
            "teach": text,
        }
        events.append(ledger.write(f))
        done.append(f)
    print(len(done), "facts,", round((time.time() - start) / len(done), 2), "s each")
    for field in ("action", "rung"):
        print(field, Counter(str(e.get(field)) for e in events))
    for q in ("edit", "paraphrase"):
        said = [ledger.ask(f[q])["answer"] for f in done]
        hits = [word_hit(s, f["answer"]) for s, f in zip(said, done)]
        print(f"{q:12} says the whole name {sum(hits) / len(hits):.3f}")
        for s, f, h in zip(said, done, hits):
            if not h:
                print("   ", f["answer"], "->", s[:60].replace("\n", " "))


if __name__ == "__main__":
    main()
