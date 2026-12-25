"""Read a network on the development sets: every part in the model at once, real answers.

    python training/read.py NETWORK.safetensors

The parts are as the network wrote them, in int8, with their keys: no check, no part trained
instead. Writes NETWORK.read.json. The exams are not read here.
"""

import json
import sys
import time
from pathlib import Path

from train import SYSTEM, load

from relic.adapters import packed_digest
from relic.hypernetwork import Parts
from relic.metrics import word_hit
from relic.model import chat_batch, load_model

SAID = ("edit", "paraphrase")
KEPT = ("same_subject", "same_relation")
ASKED = ("sentence", "question", "other question", "Turkish question")


def main(path: Path, count: int = 2000) -> None:
    from safetensors import safe_open

    with safe_open(path, "pt") as f:
        name = json.loads(f.metadata()["shape"])["model"]
    tok, model = load_model(name)
    parts = Parts(model, tok, path)
    parts.CACHE = count
    start, out = time.time(), {"network": parts.sha256}

    def ask(prompts, records=None, digests=None):
        """Answers, and the entries each question opened."""
        turns = [
            [{"role": "system", "content": SYSTEM}, {"role": "user", "content": p}]
            for p in prompts
        ]
        said, opened = [], []
        for i in range(0, len(turns), 48):
            some = turns[i : i + 48]
            if records is None:
                said += chat_batch(tok, model, some, 24, 48)
                continue
            with parts.on(records, digests):
                said += chat_batch(tok, model, some, 24, 48)
                opened += parts.opened
        return said, opened

    def show(kind, **row):
        out[kind] = {k: round(sum(v) / len(v), 4) for k, v in row.items()}
        out[kind]["n"] = len(next(iter(row.values())))
        print(f"{time.time() - start:5.0f}s {kind:18}", out[kind], flush=True)

    def written(facts):
        records = {f"f{i:04}": parts.write(f["teach"]) for i, f in enumerate(facts)}
        return records, {k: packed_digest(r) for k, r in records.items()}

    def says(kind, facts, records, digests):
        some = [(f"f{i:04}", f) for i, f in enumerate(facts) if f[kind]]
        said, opened = ask([f[kind] for _, f in some], records, digests)
        show(
            kind,
            says=[word_hit(s, f["answer"]) for s, (_, f) in zip(said, some)],
            own_opens=[n in o for o, (n, _) in zip(opened, some)],
            another_opens=[bool(set(o) - {n}) for o, (n, _) in zip(opened, some)],
        )

    dev = load("dev_facts")
    facts, few = dev["facts"][:count], dev["facts"][: count // 4]
    records, digests = written(facts)
    print(f"{time.time() - start:5.0f}s wrote {len(facts)}", flush=True)
    for kind in SAID:
        says(kind, facts, records, digests)
    for kind, prompts in (
        *((k, [f[k] for f in few]) for k in KEPT),
        ("unrelated", dev["unrelated"][: count // 4]),
    ):
        plain, _ = ask(prompts)
        said, opened = ask(prompts, records, digests)
        same = [a == b for a, b in zip(plain, said)]
        show(kind, kept=same, a_part_opens=[bool(o) for o in opened])
    prompts = [f["paraphrase"] for f in few]
    plain, _ = ask(prompts)
    show("unedited", says=[word_hit(s, f["answer"]) for s, f in zip(plain, few)])
    show("all removed", kept=[a == b for a, b in zip(plain, ask(prompts, {}, {})[0])])
    facts = load("dev_questions")
    records, digests = written(facts)
    for kind in ASKED:
        says(kind, facts, records, digests)
    path.with_suffix(".read.json").write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main(Path(sys.argv[1]), *map(int, sys.argv[2:]))
