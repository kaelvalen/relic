"""Which CounterFact and zsRE facts a run may use, so that no fact is drawn twice.

Copied from the archive (adapter_only, notless_eval, router_v4_calibrate, external), where the earlier
runs still use them. The order of every random call matters: another order is another draw, and the
network's training facts would change.
"""

from __future__ import annotations

import json
import random
from pathlib import Path

CONFIRM = Path("results/live_learning/confirm")
DEV_SEED = 66
DEV_N = 500
FRESH_N = 400
FRESH_SEED = 136
FRESH170_SEED = 170
FRESH175_SEED = 175
FRESH_SET = {"counterfact": "cf", "zsre": "zs"}


def adapt_counterfact(item: dict) -> dict | None:
    rw = item.get("requested_rewrite") or {}
    prompt = rw.get("prompt") or ""
    subject = rw.get("subject") or ""
    target = (rw.get("target_new") or {}).get("str") or ""
    paras = item.get("paraphrase_prompts") or []
    if not (prompt and subject and target and paras):
        return None
    probe = prompt.replace("{}", subject).strip()
    para = paras[0].replace("{}", subject).strip()
    if para == probe or subject.lower() not in para.lower():
        return None
    return {
        "subject": subject,
        "relation": str(rw.get("relation_id") or "external"),
        "answer": target,
        "teach": f"{probe} {target}",
        "probe": probe,
        "paraphrase": para,
    }


def adapt_zsre(item: dict) -> dict | None:
    src = (item.get("src") or "").strip()
    answers = item.get("answers") or []
    subject = item.get("subject") or ""
    para = (item.get("rephrase") or item.get("alt") or "").strip()
    if not (src and answers and subject and para):
        return None
    if para == src or subject.lower() not in para.lower():
        return None
    return {
        "subject": subject,
        "relation": "external",
        "answer": answers[0],
        "teach": f"{src} {answers[0]}",
        "probe": src,
        "paraphrase": para,
    }


def _templates_by_relation(raw_cf):
    by_relation = {}
    for record in raw_cf:
        rw = record["requested_rewrite"]
        by_relation.setdefault(rw["relation_id"], []).append(rw["prompt"])
    return by_relation


def _other_template(rng, by_relation, relation=None):
    relations = sorted(r for r in by_relation if r != relation)
    return rng.choice(by_relation[rng.choice(relations)])


def build_dev(raw_cf, raw_zsre, test_subjects):
    rng = random.Random(DEV_SEED)
    by_relation = _templates_by_relation(raw_cf)
    cf = []
    for record in raw_cf:
        fact = adapt_counterfact(record)
        if fact is None or fact["subject"] in test_subjects:
            continue
        paras = [
            p.replace("{}", fact["subject"]).strip()
            for p in record["paraphrase_prompts"]
            if fact["subject"].lower() in p.replace("{}", fact["subject"]).lower()
        ]
        fact["paraphrases"] = paras
        fact["relation_id"] = record["requested_rewrite"]["relation_id"]
        cf.append(fact)
    zs = [
        f
        for f in (adapt_zsre(item) for item in raw_zsre)
        if f is not None and f["subject"] not in test_subjects
    ]
    for f in zs:
        f["paraphrases"] = [f["paraphrase"]]
        f["relation_id"] = None
    rng.shuffle(cf)
    rng.shuffle(zs)
    dev, seen = [], set()
    for pool in (cf, zs):
        taken = 0
        for f in pool:
            if taken == DEV_N:
                break
            if f["subject"] in seen:
                continue
            seen.add(f["subject"])
            f["negative"] = _other_template(rng, by_relation, f["relation_id"]).replace(
                "{}", f["subject"]
            )
            dev.append(f)
            taken += 1
    return dev


def draw_facts(n_per, seed=126, exclude=frozenset()):
    """Facts no earlier decision saw, with the CounterFact records for the E3 prompts."""
    raw_cf = json.loads((CONFIRM / "raw/counterfact.json").read_text())
    raw_zs = json.loads((CONFIRM / "raw/zsre.json").read_text())
    used = {
        f["subject"]
        for name in ("external_counterfact_n1000.json", "external_zsre_n1000.json")
        for f in json.loads((CONFIRM / name).read_text())["facts"]
    }
    used |= {f["subject"] for f in build_dev(raw_cf, raw_zs, used)}
    fresh = json.loads((CONFIRM / "rank2_fresh_facts.json").read_text())["sets"]
    used |= {f["subject"] for facts in fresh.values() for f in facts}
    used |= set(exclude)
    rng = random.Random(seed)
    sets, records = {}, {}
    for ds, raw, adapt in (
        ("cf", raw_cf, adapt_counterfact),
        ("zs", raw_zs, adapt_zsre),
    ):
        pool = [(adapt(r), r) for r in raw]
        pool = [(f, r) for f, r in pool if f and f["subject"] not in used]
        rng.shuffle(pool)
        facts, kept, seen = [], [], set()
        for f, r in pool:
            if len(facts) == n_per:
                break
            if f["subject"] in seen or not f.get("paraphrase"):
                continue
            seen.add(f["subject"])
            f["id"] = f"{ds}{len(facts):04d}"
            facts.append(f)
            kept.append(r)
        sets[ds], records[ds] = facts, kept
    assert not {f["subject"] for fs in sets.values() for f in fs} & used
    return sets, records["cf"], raw_cf


def fresh_facts(dataset: str):
    """The E137 draw: (facts, CounterFact records for E3 prompts, raw CounterFact)."""
    seen = {f["subject"] for fs in draw_facts(150)[0].values() for f in fs}
    sets, cf_records, raw_cf = draw_facts(FRESH_N, seed=FRESH_SEED, exclude=seen)
    return sets[FRESH_SET[dataset]], cf_records, raw_cf


def _bmike_subjects() -> set[str]:
    out: set[str] = set()
    bmike_path = CONFIRM / "raw/bmike_counterfact_tr.json"
    if bmike_path.exists():
        bm = json.loads(bmike_path.read_text())
        for row in bm if isinstance(bm, list) else bm.values():
            if isinstance(row, dict):
                if isinstance(row.get("subject"), str):
                    out.add(row["subject"])
                rr = row.get("requested_rewrite")
                if isinstance(rr, dict) and isinstance(rr.get("subject"), str):
                    out.add(rr["subject"])
    return out


def fresh170_facts(dataset: str):
    """E167 fresh draw (seed 170, 400/dataset), strictly disjoint from all prior draws."""
    seen = {f["subject"] for fs in draw_facts(150)[0].values() for f in fs}
    for ds in ("counterfact", "zsre"):
        fs, _, _ = fresh_facts(ds)
        seen |= {f["subject"] for f in fs}
    seen |= _bmike_subjects()
    sets, cf_records, raw_cf = draw_facts(FRESH_N, seed=FRESH170_SEED, exclude=seen)
    return sets[FRESH_SET[dataset]], cf_records, raw_cf


def fresh175_facts(dataset: str):
    """SS169 fresh draw (seed 175, 400/dataset), strictly disjoint from E126/E137/E168/BMIKE."""
    seen = {f["subject"] for fs in draw_facts(150)[0].values() for f in fs}
    for ds in ("counterfact", "zsre"):
        for fn in (fresh_facts, fresh170_facts):
            fs, _, _ = fn(ds)
            seen |= {f["subject"] for f in fs}
    seen |= _bmike_subjects()
    sets, cf_records, raw_cf = draw_facts(FRESH_N, seed=FRESH175_SEED, exclude=seen)
    return sets[FRESH_SET[dataset]], cf_records, raw_cf
