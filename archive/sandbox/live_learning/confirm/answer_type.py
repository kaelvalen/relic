"""SS173 (draft): does the stored answer have the type the question asks for?

The router masks the subject and never reads the answer, so "X is in" (Europe) opens for
"What country is X in?". This check vetoes a route when the question names a place or
language type and the stored answer is confidently of another type. No language model.

    .venv/bin/python archive/sandbox/live_learning/confirm/answer_type.py near
    (parts: near, labels, en, tr; each writes answer_type_<part>.json)
"""

from __future__ import annotations

import argparse
import collections
import json
import random
import re
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "text")]
CONFIRM = Path("results/live_learning/confirm")
SEED = 173
MARGIN = 0.03  # closer than this between the two best types: abstain, no veto

EXEMPLARS = {
    "country": "France,Japan,Brazil,Nigeria,Canada,Germany,India,Norway,Egypt,"
    "Australia,Italy,Mexico,Poland,Turkey,China,Iran,Peru,Kenya,Greece,Sweden",
    "city": "Paris,Chicago,Osaka,Milan,Lagos,Berlin,Mumbai,Oslo,Cairo,Sydney,Rome,"
    "Boston,Warsaw,Istanbul,Shanghai,Tehran,Lima,Nairobi,Athens,Stockholm",
    "region": "Bavaria,Texas,Ontario,Andalusia,Hokkaido,California,Tuscany,"
    "Queensland,Scotland,Punjab,Quebec,Saxony,Florida,Normandy,Catalonia",
    "language": "French language,Japanese language,Arabic,Swedish,Hindi,English,"
    "German,Spanish,Russian,Italian,Dutch,Finnish,Latin,Korean,Greek language",
    "other": "Marie Curie,John Smith,Akira Kurosawa,Toyota,Microsoft,Nestle,CBS,jazz,"
    "guitar,physicist,Buddhism,1987,4 May 1912,Manchester United,pope,midfielder,"
    "Liberal Party,the Beatles,chromosome 7,protein",
}
CONTINENTS = {
    "europe",
    "asia",
    "africa",
    "antarctica",
    "north america",
    "south america",
    "oceania",
}
_NOUN = r"(continent|country|nation|city|town|state|province|region|language)\b"
_ASKED = [
    re.compile(p, re.IGNORECASE)
    for p in (
        r"\b(?:what|which)\s+(?:\w+\s+){0,2}?" + _NOUN,
        r"\b(?:what|which) (?:is|was|are|were) the (?:\w+ ){0,3}?" + _NOUN,
        r"\b(administrative territorial entity)\b",
        r"\bhangi\s+(?:\w+\s+)?(ülke|kıta|şehir|şehr|kent|dil|bölge|eyalet)",
    )
]
_TYPE = {
    "nation": "country",
    "town": "city",
    "state": "region",
    "province": "region",
    "administrative territorial entity": "region",
    "ülke": "country",
    "kıta": "continent",
    "şehir": "city",
    "şehr": "city",
    "kent": "city",
    "dil": "language",
    "bölge": "region",
    "eyalet": "region",
}


def asked_type(question: str) -> str | None:
    """The place or language type a question names, or None."""
    for pattern in _ASKED:
        m = pattern.search(question)
        if m:
            word = m[1].lower()
            return _TYPE.get(word, word)
    return None


def compatible(asked: str | None, stored: str | None) -> bool:
    if asked is None or stored is None or asked == stored:
        return True
    return {asked, stored} == {"city", "region"}


class AnswerTyper:
    """Nearest exemplars in a frozen sentence encoder; continents are a closed list."""

    def __init__(self, encode):
        self.encode = encode
        self.names = list(EXEMPLARS)
        words = [(t, w) for t in self.names for w in EXEMPLARS[t].split(",")]
        self.labels = np.array([t for t, _ in words])
        self.vecs = encode([w for _, w in words])

    def types(self, answers: list[str]) -> dict[str, str | None]:
        out: dict[str, str | None] = {}
        for a, sims in zip(answers, self.encode(answers) @ self.vecs.T):
            if a.strip().lower() in CONTINENTS:
                out[a] = "continent"
                continue
            top3 = [np.sort(sims[self.labels == t])[-3:].mean() for t in self.names]
            second, best = np.sort(top3)[-2:]
            sure = best - second >= MARGIN
            out[a] = self.names[int(np.argmax(top3))] if sure else None
        return out


def hybrid_router(index, relenc, verifier):
    """The hybrid router at the thresholds calibrated on development facts (2026-12-19)."""
    from relic.router import RELATION_TAU, HybridTwoStageRouter

    saved = json.loads((CONFIRM / "hybrid_router_eval.json").read_text())
    cal = saved["calibration"]["vnext_bge"]
    return HybridTwoStageRouter(
        index,
        relenc,
        verifier,
        tau=cal["verify_tau"],
        tau_q=cal["tau_q"],
        tau_tr=cal["tau_tr"],
        w_cloze=cal["w_cloze"],
        w_q=cal["w_q"],
        relation_tau=RELATION_TAU,
    )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("part", choices=["near", "labels", "en", "tr"])
    ap.add_argument("--n", type=int, default=200, help="sample per set of en and tr")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--threads", type=int, default=5)
    a = ap.parse_args()

    import torch
    from router_vnext_eval import _bmike_e3_for_col_b, load_eval_bundle

    from relic.router import (
        RELATION_TAU,
        RouterV7,
        SubjectIndex,
        clause_with_span,
        make_scorer,
        relation_text,
    )
    from relic.verifier import make_verifier

    torch.set_num_threads(a.threads)
    b = load_eval_bundle()
    relenc = make_scorer("relenc", device=a.device)
    verifier = make_verifier("bge_m3", device=a.device)
    mpnet = make_scorer("mpnet", device=a.device).model
    typer = AnswerTyper(
        lambda ts: mpnet.encode(ts, normalize_embeddings=True, show_progress_bar=False)
    )
    report: dict = {"prereg": "SS173 draft, exploratory", "part": a.part, "sets": {}}

    def read(name, items):
        """items: (fact, query, aliases). Each fact is alone in its store."""
        routers, pairs, masked, now = [], [], [], []
        for f, q, aliases in items:
            entry = {**f, "id": "a", "aliases": aliases}
            entry["relation"] = f.get("relation_id") or f.get("relation")
            index = SubjectIndex(morphology=True)
            index.add("a", entry)
            r = hybrid_router(index, relenc, verifier)
            routers.append(r)
            for fid, span in zip(*r.candidates(q)):
                masked.append(relation_text(q, span))
                pairs.append(r._verifier_item(clause_with_span(q, span)[0], fid))
        verifier.score_batch(pairs)  # both fill a cache in batches
        relenc.prefetch(masked)
        for f, q, aliases in items:
            entry = {**f, "id": "a", "aliases": aliases}
            entry["relation"] = f.get("relation_id") or f.get("relation")
            v7 = RouterV7([entry], relenc, 0.7501, {}, RELATION_TAU)
            now.append(v7.route(q)[0] is not None)
        hybrid = np.array(
            [r.route(q)[0] is not None for r, (_, q, _) in zip(routers, items)]
        )
        types = typer.types(sorted({f["answer"] for f, _, _ in items}))
        fits = np.array(
            [compatible(asked_type(q), types[f["answer"]]) for f, q, _ in items]
        )
        now = np.array(now)
        arms = {"relenc": now, "relenc+type": now & fits}
        arms |= {"hybrid": hybrid, "hybrid+type": hybrid & fits}
        report["sets"][name] = {"n": len(items)} | {
            k: round(float(v.mean()), 4) for k, v in arms.items()
        }
        return arms

    if a.part == "near":
        facts = {f["id"]: f for f in b["e137_facts"]}
        for kind in ("near", "uniform"):
            qs = [q for q in b["e137_questions"] if q["kind"] == kind]
            arms = read(f"e137_{kind}", [(facts[q["id"]], q["query"], []) for q in qs])
            pairs = collections.Counter(
                f"{facts[q['id']]['relation']}>{q['relation']}"
                for q, k in zip(qs, arms["hybrid+type"])
                if k
            )
            report["sets"][f"e137_{kind}"]["left_by_pair"] = pairs.most_common()
    elif a.part == "labels":
        facts = b["cf_test"] + b["e137_facts"]
        items, labels = [], []
        for x in b["e142_items"]:
            f = next(f for f in facts if f["teach"] == x["stored_fact"])
            items.append((f, x["question"], []))
            labels.append(x["label"])
        arms = read("e142", items)
        labels = np.array(labels)
        report["routed_by_label"] = {
            lab: {"n": int((labels == lab).sum())}
            | {k: int(v[labels == lab].sum()) for k, v in arms.items()}
            for lab in ("legit", "leak")
        }
        dev = {}
        types_of = {"P30": "continent", "P17": "country", "P27": "country"}
        types_of |= dict.fromkeys(("P36", "P19", "P20", "P740"), "city")
        types_of |= dict.fromkeys(("P103", "P1412", "P37", "P407", "P364"), "language")
        for f in b["dev"]:
            if f.get("relation_id") in types_of:
                dev.setdefault(f["answer"], types_of[f["relation_id"]])
        got = typer.types(list(dev))
        sure = [x for x in dev if got[x]]
        report["typing_on_dev"] = {
            "n": len(dev),
            "abstained": len(dev) - len(sure),
            "right": sum(got[x] == dev[x] for x in sure),
        }
    else:
        bm = b["bmike_facts"]
        negs = _bmike_e3_for_col_b(bm)
        pick = random.Random(SEED).sample(range(len(bm)), a.n)
        lang = a.part
        alias = [[bm[i]["tr"]["subject"]] if lang == "tr" else [] for i in pick]
        own = [(bm[i], bm[i][lang]["rephrase"], al) for i, al in zip(pick, alias)]
        read(f"bmike_{lang}_own", own)
        other = [(bm[i], negs[i][lang], al) for i, al in zip(pick, alias)]
        read(f"bmike_{lang}_other_relation", other)
        if lang == "en":
            para = zip(b["cf_test"], b["cf_kinds"]["paraphrase"][0])
            read("cf_paraphrase", [(f, q, []) for f, q in para][: a.n])
    out = CONFIRM / f"answer_type_{a.part}.json"
    out.write_text(json.dumps(report, indent=1, ensure_ascii=False))
    print(json.dumps(report, ensure_ascii=False))


if __name__ == "__main__":
    main()
