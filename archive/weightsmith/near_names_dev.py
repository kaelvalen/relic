"""Development reading: does the key tell apart people and things that share part of a name?

For the 300 training facts key.py holds out, how often the fact's own part opens when the question
is as it was, misspelled, about an invented name (one word from another subject), or about a real
CounterFact subject that shares all words but one. The last two should stay shut. Reads the three
networks, and RELIC's router, which is told the subject. No answers are generated.
"""

import json
import re
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "archive"), str(ROOT / "weightsmith")]
import relic  # the earlier package, before export puts the present one on the path

import export
import key as trainer
import numpy as np
import torch

from relic.hypernetwork import Key
from relic.model import load_model
from relic.router import RELATION_TAU, RouterV7, make_scorer

TAU = 0.7501  # the ledger's default
NETWORKS = ("network", "network-typos", "network-newline")


def words(name: str) -> list[str]:
    return re.findall(r"[\w'.-]+", name.lower())


def namesakes(subjects, known) -> dict[str, list[str]]:
    """For each of `subjects`, those in `known` with as many words, all the same but one.

    The shared words have a longer one than three letters, so "The X" and "The Y" do not count."""
    by_rest = defaultdict(set)
    for s in known:
        ws = words(s)
        for i in range(len(ws)):
            rest = (*ws[:i], None, *ws[i + 1 :])
            if any(w and len(w) > 3 for w in rest):
                by_rest[rest].add(s)
    out = {}
    for s in subjects:
        ws = words(s)
        found = {
            t
            for i in range(len(ws))
            for t in by_rest[(*ws[:i], None, *ws[i + 1 :])]
            if words(t) != ws
        }
        out[s] = sorted(found - set(subjects))
    return out


def held_out():
    """The facts key.py holds out, and every subject of the draw."""
    import pyarrow.parquet as pq

    path = export.HERE / f"facts_{export.POOL}_fours.parquet"
    names = [f"text_{j}" for j in range(export.T_TEXT)]
    table = pq.read_table(path, columns=names)
    ids = np.stack([c.to_numpy() for c in table.columns], 1)
    texts, fact = np.unique(ids, axis=0, return_inverse=True)
    unseen = set(fact.reshape(-1)[-export.UNSEEN * len(export.KINDS) :])
    train = np.array([f for f in range(len(texts)) if f not in unseen])
    np.random.default_rng(1).shuffle(train)
    return texts, train[: trainer.HELD_OUT]


@torch.no_grad()
def main() -> None:
    from adapter_only import CONFIRM
    from safetensors import safe_open

    texts, held = held_out()
    tok, model = load_model(export.MODEL)
    drawn = {f["teach"]: f for f in export.draw()[0]}
    pad = tok.pad_token_id
    facts = [
        drawn[t]
        for t in tok.batch_decode([[i for i in texts[h] if i != pad] for h in held])
    ]
    raw = json.loads((CONFIRM / "raw/counterfact.json").read_text())
    known = sorted({r["requested_rewrite"]["subject"] for r in raw})
    real = namesakes([f["subject"] for f in facts], known)
    rng = np.random.default_rng(5)
    asked = defaultdict(list)  # kind -> (fact, question)
    for j, f in enumerate(facts):
        s = f["subject"]
        for p in (f["probe"], f["paraphrase"]):
            asked["as it was"].append((j, p))
            asked["misspelled"].append((j, trainer.misspell(p, s, rng)))
            other = trainer.other_name(p, s, known, rng)
            if other:
                asked["invented name"].append((j, other))
            if real[s] and s in p:
                asked["real namesake"].append((j, p.replace(s, rng.choice(real[s]))))
    print({k: len(v) for k, v in asked.items()}, "for example:")
    print(*[p[-80:] for _, p in asked["real namesake"][:8]], sep="\n")

    states = {
        k: trainer.states_of([p for _, p in v], tok, model) for k, v in asked.items()
    }
    lens = torch.tensor([sum(i != pad for i in texts[h]) for h in held])
    mask = (torch.arange(export.T_TEXT)[None] < lens[:, None]).long().cuda()
    text = {b: trainer.after(b, texts[held], mask, tok, model) for b in ("", "\n")}
    for name in NETWORKS:
        path = export.network_path().with_name(f"{name}.safetensors")
        with safe_open(path, "pt") as f:
            before = json.loads(f.metadata()["shape"]).get("before_key", "")
            own = {k[4:]: f.get_tensor(k) for k in f.keys() if k.startswith("key.")}
        key = Key(text[before].shape[-1], export.KEY_WIDTH, export.SKIP).cuda()
        key.load_state_dict(own)
        k, w = key.write(text[before], mask)
        row = {}
        for kind, (h, last) in states.items():
            who = torch.tensor([j for j, _ in asked[kind]]).cuda()
            match = torch.einsum("nsd,ntd->nst", key.ask(h.cuda(), last.cuda()), k[who])
            row[kind] = (key.pool(match.amax(1), w[who]) > 0).float().mean().item()
        print(f"{name:16}", {q: round(v, 3) for q, v in row.items()}, flush=True)
    router = RouterV7(
        facts, make_scorer("lang_split", "cpu"), TAU, None, dict(RELATION_TAU)
    )
    row = {
        q: np.mean([router.route(p)[0] == j for j, p in v]) for q, v in asked.items()
    }
    print(f"{'router':16}", {q: round(float(v), 3) for q, v in row.items()})


if __name__ == "__main__":
    main()
