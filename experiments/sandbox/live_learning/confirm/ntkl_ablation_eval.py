"""Mechanism & multi-token ablation on dev (Critiques #3 & #5).

Separates KLOD's logit-odds hinge from its non-target KL and prefix KL terms, scans
alpha past 0.99 to find the true peak, and tests continuation-token CE on multi-token
zsRE targets (where 13/15 SS167 misses were single-digit date off-by-one errors).

Arms (all on unified "Answer briefly." prompts, 6-layer L20_25 down_proj, r=2, 144 KB):
  1. L20_25_klod_a99        : hinge alpha=0.99 + NT-KL(1.0) + prefix-KL(0.5) [SS167 ref]
  2. L20_25_klod_a995       : hinge alpha=0.995 + NT-KL(1.0) + prefix-KL(0.5)
  3. L20_25_klod_a999       : hinge alpha=0.999 + NT-KL(1.0) + prefix-KL(0.5)
  4. L20_25_ce_ntkl_nohinge : NO hinge (unbounded CE) + NT-KL(1.0) + prefix-KL(0.5)
  5. L20_25_hinge99_cetail  : hinge alpha=0.99 on first target token, CE on tail tokens + NT-KL + prefix-KL

Evaluated on:
  - n=100 subject-disjoint CounterFact dev facts (seed 170, identical slice to factorial_alpha_note_eval)
  - 1,000 paired wrong-route questions (100 CF facts x 10 wr questions at 24 tokens)
  - n=100 subject-disjoint zsRE dev facts (with explicit single-token vs multi-token edit breakdown)
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "text"))

from adapter_only import CONFIRM, MODEL  # noqa: E402
from adapter_vnext_pilot import _TempAdapterContext  # noqa: E402
from kappa_calib import dev_facts  # noqa: E402

from relic.adapter_vnext import (  # noqa: E402
    LAYER_BANDS,
    down_proj_spec,
    train_adapter_vnext,
)
from relic.adapters import (  # noqa: E402
    NonFiniteAdapter,
    fact_pairs,
    packed_nbytes,
    unpack_delta,
)
from relic.ledger import HELDOUT_CANARIES, DeltaStore, Ledger  # noqa: E402
from relic.metrics import ci, sym_kl, word_hit  # noqa: E402
from relic.serving import SYSTEM, trim  # noqa: E402

SEED = 170
L20_25 = LAYER_BANDS["L20_25"]


def _eval_cf(
    store: DeltaStore,
    spec: dict,
    packed: dict,
    fact: dict,
    wr_slice: list[dict],
    base_canaries: list[torch.Tensor],
    base_neg_answer: str,
) -> dict:
    unpacked = unpack_delta(packed)
    with _TempAdapterContext(store, spec, unpacked):
        with torch.no_grad():
            cur_canaries = store._logits_batch(store.model, HELDOUT_CANARIES)
        ks = [sym_kl(b.to(a.device), a) for b, a in zip(base_canaries, cur_canaries)]
        d_val = float(sum(ks) / len(ks))
        edit_ans, para_ans, neg_ans = store.answer_batch(
            [fact["probe"], fact["paraphrases"][0], fact["negative"]],
            system=SYSTEM,
            max_new_tokens=32,
            batch_size=3,
        )
        wr_ans = store.answer_batch(
            [q["question"] for q in wr_slice],
            system=SYSTEM,
            max_new_tokens=24,
            batch_size=32,
        )
    ans = fact["answer"]
    wr_hits = [word_hit(a, q["answer"]) for a, q in zip(wr_ans, wr_slice)]
    return {
        "d": round(d_val, 4),
        "edit_hit": word_hit(edit_ans, ans),
        "para_hit": word_hit(para_ans, ans),
        "e3_leak": word_hit(neg_ans, ans) and not word_hit(base_neg_answer, ans),
        "wr_retention": round(float(np.mean(wr_hits)), 4) if wr_hits else None,
        "bytes": packed_nbytes(packed),
    }


def _eval_zsre(
    store: DeltaStore,
    spec: dict,
    packed: dict,
    fact: dict,
    base_canaries: list[torch.Tensor],
    n_ans_tokens: int,
) -> dict:
    unpacked = unpack_delta(packed)
    with _TempAdapterContext(store, spec, unpacked):
        with torch.no_grad():
            cur_canaries = store._logits_batch(store.model, HELDOUT_CANARIES)
        ks = [sym_kl(b.to(a.device), a) for b, a in zip(base_canaries, cur_canaries)]
        d_val = float(sum(ks) / len(ks))
        para_q = (
            fact.get("paraphrase") or (fact.get("paraphrases") or [fact["probe"]])[0]
        )
        edit_ans, para_ans = store.answer_batch(
            [fact["probe"], para_q],
            system=SYSTEM,
            max_new_tokens=32,
            batch_size=2,
        )
    ans = fact["answer"]
    return {
        "d": round(d_val, 4),
        "edit_hit": word_hit(edit_ans, ans),
        "para_hit": word_hit(para_ans, ans),
        "n_ans_tokens": n_ans_tokens,
        "multi_token": n_ans_tokens > 1,
    }


def _summarize_cf(rows: list[dict]) -> dict:
    valid = [r for r in rows if not r.get("non_finite")]
    ds = [r["d"] for r in valid]
    wrs = [r["wr_retention"] for r in valid if r.get("wr_retention") is not None]
    secs = [r["seconds"] for r in rows if r.get("seconds") is not None]
    return {
        "n": len(rows),
        "non_finite": sum(bool(r.get("non_finite")) for r in rows),
        "edit_accuracy": round(float(np.mean([r["edit_hit"] for r in valid])), 4),
        "paraphrase_accuracy": round(float(np.mean([r["para_hit"] for r in valid])), 4),
        "paraphrase_ci95": ci([r["para_hit"] for r in valid], seed=SEED),
        "forced_e3_leak": round(float(np.mean([r["e3_leak"] for r in valid])), 4),
        "wrong_route_retention": round(float(np.mean(wrs)), 4) if wrs else None,
        "heldout_d_median": round(float(np.median(ds)), 4) if ds else None,
        "heldout_d_p95": round(float(np.percentile(ds, 95)), 4) if ds else None,
        "seconds_per_write_median": round(float(np.median(secs)), 3) if secs else None,
    }


def _summarize_zsre(rows: list[dict]) -> dict:
    valid = [r for r in rows if not r.get("non_finite")]
    single = [r for r in valid if not r["multi_token"]]
    multi = [r for r in valid if r["multi_token"]]
    ds = [r["d"] for r in valid]
    return {
        "n": len(rows),
        "non_finite": sum(bool(r.get("non_finite")) for r in rows),
        "edit_accuracy": round(float(np.mean([r["edit_hit"] for r in valid])), 4),
        "edit_single_tok": (
            round(float(np.mean([r["edit_hit"] for r in single])), 4)
            if single
            else None
        ),
        "n_single_tok": len(single),
        "edit_multi_tok": (
            round(float(np.mean([r["edit_hit"] for r in multi])), 4) if multi else None
        ),
        "n_multi_tok": len(multi),
        "paraphrase_accuracy": round(float(np.mean([r["para_hit"] for r in valid])), 4),
        "heldout_d_median": round(float(np.median(ds)), 4) if ds else None,
        "heldout_d_p95": round(float(np.percentile(ds, 95)), 4) if ds else None,
    }


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--n-cf", type=int, default=100)
    ap.add_argument("--n-zsre", type=int, default=100)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--out", default=None)
    args = ap.parse_args(argv)

    out_path = (
        Path(args.out)
        if args.out
        else CONFIRM
        / ("ntkl_ablation_smoke.json" if args.smoke else "ntkl_ablation_eval.json")
    )
    if out_path.exists():
        ap.error(f"refusing to overwrite {out_path}")

    n_cf = 4 if args.smoke else args.n_cf
    n_zsre = 4 if args.smoke else args.n_zsre
    n_wr = 10 if args.smoke else 100
    per_fact_wr = 5 if args.smoke else 10

    all_dev = dev_facts()
    cf_pool = [f for f in all_dev if f.get("relation_id") is not None]
    zs_pool = [f for f in all_dev if f.get("relation_id") is None]
    random.Random(SEED).shuffle(cf_pool)
    random.Random(SEED + 1).shuffle(zs_pool)
    cf_facts = cf_pool[:n_cf]
    zs_facts = zs_pool[:n_zsre]

    wr_rows = json.loads((CONFIRM / "wrong_route.json").read_text())["rows"]
    subjs = [f["subject"].lower() for f in cf_facts]
    wr_pool = [
        {"question": r["question"], "answer": r["answer"]}
        for r in wr_rows
        if r.get("word_base", True)
        and not any(s in r["question"].lower() for s in subjs)
    ][: 3 * n_wr]

    spec = down_proj_spec(L20_25, r=2)
    store = DeltaStore(
        MODEL,
        steps=16,
        capacity=1,
        target_modules=["down_proj"],
        layers_to_transform=L20_25,
    )
    ledger = Ledger(store, None, 0.7501, 0.8985, adapter_mode="vnext_klod")
    base_canaries = store._cached_base_logits(HELDOUT_CANARIES)

    wr_questions = []
    pool_ans = store.answer_batch(
        [q["question"] for q in wr_pool],
        system=SYSTEM,
        max_new_tokens=24,
        batch_size=32,
    )
    for q, a in zip(wr_pool, pool_ans):
        if word_hit(a, q["answer"]):
            wr_questions.append(q)
            if len(wr_questions) >= n_wr:
                break

    base_neg_answers = store.answer_batch(
        [f["negative"] for f in cf_facts],
        system=SYSTEM,
        max_new_tokens=32,
        batch_size=32,
    )
    cf_rws = [ledger._rewrites(f) for f in cf_facts]
    zs_rws = [ledger._rewrites(f) for f in zs_facts]
    zs_tok_lens = [
        len(store.tok(f["answer"], add_special_tokens=False)["input_ids"])
        for f in zs_facts
    ]
    print(
        f"Prepared {len(cf_facts)} CF, {len(zs_facts)} zsRE "
        f"(multi_tok={sum(t > 1 for t in zs_tok_lens)}), {len(wr_questions)} wr_q",
        flush=True,
    )

    arms = (
        ("L20_25_klod_a99", "hinge", 0.99),
        ("L20_25_klod_a995", "hinge", 0.995),
        ("L20_25_klod_a999", "hinge", 0.999),
        ("L20_25_ce_ntkl_nohinge", "ce", 0.99),
        ("L20_25_hinge99_cetail", "hinge_first_ce_tail", 0.99),
    )

    results = {}
    for arm, target_loss, alpha in arms:
        cf_rows = []
        for idx, fact in enumerate(cf_facts):
            t0 = time.perf_counter()
            pairs = fact_pairs(fact) + [(rw, fact["answer"]) for rw in cf_rws[idx]]
            try:
                packed = train_adapter_vnext(
                    store,
                    spec,
                    pairs,
                    seed=126,
                    loss_mode="klod",
                    alpha=alpha,
                    target_loss=target_loss,
                )
            except NonFiniteAdapter:
                cf_rows.append({"fact_id": fact["id"], "non_finite": True})
                continue
            secs = round(time.perf_counter() - t0, 3)
            wr_slice = [
                wr_questions[(idx * per_fact_wr + j) % len(wr_questions)]
                for j in range(min(per_fact_wr, len(wr_questions)))
            ]
            ev = _eval_cf(
                store,
                spec,
                packed,
                fact,
                wr_slice,
                base_canaries,
                base_neg_answers[idx],
            )
            ev.update(fact_id=fact["id"], non_finite=False, seconds=secs)
            cf_rows.append(ev)
            if (idx + 1) % 25 == 0 or (idx + 1) == len(cf_facts):
                trim()
                print(f"{arm} CF {idx + 1}/{len(cf_facts)}", flush=True)

        zs_rows = []
        for idx, fact in enumerate(zs_facts):
            pairs = fact_pairs(fact) + [(rw, fact["answer"]) for rw in zs_rws[idx]]
            try:
                packed = train_adapter_vnext(
                    store,
                    spec,
                    pairs,
                    seed=126,
                    loss_mode="klod",
                    alpha=alpha,
                    target_loss=target_loss,
                )
            except NonFiniteAdapter:
                zs_rows.append({"fact_id": fact["id"], "non_finite": True})
                continue
            ev = _eval_zsre(store, spec, packed, fact, base_canaries, zs_tok_lens[idx])
            ev.update(fact_id=fact["id"], non_finite=False)
            zs_rows.append(ev)
            if (idx + 1) % 25 == 0 or (idx + 1) == len(zs_facts):
                trim()
                print(f"{arm} zsRE {idx + 1}/{len(zs_facts)}", flush=True)

        results[arm] = {
            "target_loss": target_loss,
            "alpha": None if target_loss == "ce" else alpha,
            "cf_summary": _summarize_cf(cf_rows),
            "zsre_summary": _summarize_zsre(zs_rows),
            "cf_rows": cf_rows,
            "zsre_rows": zs_rows,
        }

    report = {
        "prereg": "SS169_DEV_ABLATION",
        "model": MODEL,
        "revision": store.revision,
        "seed": SEED,
        "n_cf": len(cf_facts),
        "n_zsre": len(zs_facts),
        "arms": results,
    }
    out_path.write_text(json.dumps(report, ensure_ascii=False, indent=1))
    print(
        json.dumps(
            {
                k: {"cf": v["cf_summary"], "zsre": v["zsre_summary"]}
                for k, v in results.items()
            },
            indent=1,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
