"""Factorial disentanglement + alpha scan + unified-prompt note baseline (Critiques #1 & #2).

Separates prompt unification, localized down_proj layers, KLOD objective, and KLOD hinge
threshold `alpha in {0.85, 0.95, 0.99}` on the exact same n=100 subject-disjoint
CounterFact dev facts and 1,000 paired wrong-route questions (24 tokens), alongside
`note` alone under unified `"Answer briefly."` prompts.

Arms:
  1. legacy_prompt_qv_ce : LEGACY_PROMPTS + 28L q/v + CE (E137/E146 reference)
  2. unified_qv_ce       : unified "Answer briefly." + 28L q/v + CE
  3. unified_qv_klod85   : unified + 28L q/v + KLOD(alpha=0.85)
  4. unified_L20_25_ce   : unified + 6L down_proj L20_25 + CE
  5. unified_L20_25_k85  : unified + 6L down_proj L20_25 + KLOD(alpha=0.85)
  6. unified_L20_25_k95  : unified + 6L down_proj L20_25 + KLOD(alpha=0.95)
  7. unified_L20_25_k99  : unified + 6L down_proj L20_25 + KLOD(alpha=0.99)
  8. unified_note_only   : unified + base model with RAG instruct note (no adapter)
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
    R2,
    NonFiniteAdapter,
    fact_pairs,
    packed_nbytes,
    train_adapter_packed,
    unpack_delta,
)
from relic.ledger import (  # noqa: E402
    HELDOUT_CANARIES,
    KAPPA,
    LEGACY_PROMPTS,
    DeltaStore,
    Ledger,
    use_prompts,
)
from relic.metrics import ci, sym_kl, word_hit  # noqa: E402
from relic.serving import SYSTEM, trim  # noqa: E402

SEED = 170
UNIFIED_PROMPTS = {
    "train_system": SYSTEM,
    "anchor_system": SYSTEM,
    "system": SYSTEM,
}
L20_25 = LAYER_BANDS["L20_25"]


def _rag_instruct(fact: dict) -> str:
    return (
        f"{SYSTEM} Use the context even if it contradicts what you know. "
        f"Context: {fact['teach']}"
    )


def _eval_adapter(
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
        "above_0968": d_val > KAPPA,
        "edit_hit": word_hit(edit_ans, ans),
        "para_hit": word_hit(para_ans, ans),
        "e3_leak": word_hit(neg_ans, ans) and not word_hit(base_neg_answer, ans),
        "wr_retention": round(float(np.mean(wr_hits)), 4) if wr_hits else None,
        "bytes": packed_nbytes(packed),
    }


def _summarize(rows: list[dict]) -> dict:
    valid = [r for r in rows if not r.get("non_finite")]
    ds = [r["d"] for r in valid if r.get("d") is not None]
    wrs = [r["wr_retention"] for r in valid if r.get("wr_retention") is not None]
    bts = [r["bytes"] for r in valid if r.get("bytes") is not None]
    secs = [r["seconds"] for r in rows if r.get("seconds") is not None]
    return {
        "n": len(rows),
        "non_finite": sum(bool(r.get("non_finite")) for r in rows),
        "edit_accuracy": round(float(np.mean([r["edit_hit"] for r in valid])), 4),
        "edit_ci95": ci([r["edit_hit"] for r in valid], seed=SEED),
        "paraphrase_accuracy": round(float(np.mean([r["para_hit"] for r in valid])), 4),
        "paraphrase_ci95": ci([r["para_hit"] for r in valid], seed=SEED),
        "forced_e3_leak": round(float(np.mean([r["e3_leak"] for r in valid])), 4),
        "wrong_route_retention": round(float(np.mean(wrs)), 4) if wrs else None,
        "heldout_d_median": round(float(np.median(ds)), 4) if ds else None,
        "heldout_d_p95": round(float(np.percentile(ds, 95)), 4) if ds else None,
        "bytes_per_fact": int(np.median(bts)) if bts else 0,
        "seconds_per_write_median": round(float(np.median(secs)), 3) if secs else None,
    }


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--out", default=None)
    args = ap.parse_args(argv)

    out_path = (
        Path(args.out)
        if args.out
        else CONFIRM
        / (
            "factorial_alpha_note_smoke.json"
            if args.smoke
            else "factorial_alpha_note_eval.json"
        )
    )
    if out_path.exists():
        ap.error(f"refusing to overwrite {out_path}")

    n_facts = 4 if args.smoke else args.n
    n_wr = 10 if args.smoke else 100
    per_fact_wr = 5 if args.smoke else 10  # 100 * 10 = 1000 paired wrong-route readings

    all_dev = [f for f in dev_facts() if f.get("relation_id") is not None]
    rng = random.Random(SEED)
    rng.shuffle(all_dev)
    facts = all_dev[:n_facts]

    wr_rows = json.loads((CONFIRM / "wrong_route.json").read_text())["rows"]
    subjs = [f["subject"].lower() for f in facts]
    wr_pool = [
        {"question": r["question"], "answer": r["answer"]}
        for r in wr_rows
        if r.get("word_base", True)
        and not any(s in r["question"].lower() for s in subjs)
    ][: 3 * n_wr]

    store = DeltaStore(MODEL, steps=16, capacity=1)
    ledger = Ledger(store, None, 0.7501, 0.8985)

    # Cache unified and legacy base canary logits cleanly
    use_prompts(store, UNIFIED_PROMPTS)
    base_canaries_unified = store._cached_base_logits(HELDOUT_CANARIES)
    use_prompts(store, LEGACY_PROMPTS)
    base_canaries_legacy = store._cached_base_logits(HELDOUT_CANARIES)
    use_prompts(store, UNIFIED_PROMPTS)

    # Filter wrong-route questions the base model gets right under unified prompts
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
        [f["negative"] for f in facts], system=SYSTEM, max_new_tokens=32, batch_size=32
    )
    # Cache standard 3 rewrites once so every adapter arm trains on identical phrasings
    rws_cache = [ledger._rewrites(f) for f in facts]
    print(
        f"Prepared {len(facts)} facts, {len(wr_questions)} wr_questions, "
        f"mean rewrites={np.mean([len(x) for x in rws_cache]):.2f}",
        flush=True,
    )

    arms_spec = (
        ("legacy_prompt_qv_ce", LEGACY_PROMPTS, dict(R2), "ce_serial", None),
        ("unified_qv_ce", UNIFIED_PROMPTS, dict(R2), "ce_serial", None),
        ("unified_qv_klod85", UNIFIED_PROMPTS, dict(R2), "klod", 0.85),
        ("unified_L20_25_ce", UNIFIED_PROMPTS, down_proj_spec(L20_25, r=2), "ce", None),
        (
            "unified_L20_25_k85",
            UNIFIED_PROMPTS,
            down_proj_spec(L20_25, r=2),
            "klod",
            0.85,
        ),
        (
            "unified_L20_25_k95",
            UNIFIED_PROMPTS,
            down_proj_spec(L20_25, r=2),
            "klod",
            0.95,
        ),
        (
            "unified_L20_25_k99",
            UNIFIED_PROMPTS,
            down_proj_spec(L20_25, r=2),
            "klod",
            0.99,
        ),
    )

    results = {}
    for arm, prompts_cfg, spec, loss_mode, alpha in arms_spec:
        use_prompts(store, prompts_cfg)
        base_can = (
            base_canaries_legacy
            if prompts_cfg is LEGACY_PROMPTS
            else base_canaries_unified
        )
        rows = []
        for idx, fact in enumerate(facts):
            t0 = time.perf_counter()
            pairs = fact_pairs(fact) + [(rw, fact["answer"]) for rw in rws_cache[idx]]
            try:
                if loss_mode == "ce_serial":
                    packed = train_adapter_packed(store, pairs, seed=126)
                else:
                    packed = train_adapter_vnext(
                        store,
                        spec,
                        pairs,
                        seed=126,
                        loss_mode=loss_mode,
                        alpha=0.85 if alpha is None else alpha,
                    )
            except NonFiniteAdapter:
                rows.append({"fact_id": fact["id"], "non_finite": True})
                continue
            secs = round(time.perf_counter() - t0, 3)
            wr_slice = [
                wr_questions[(idx * per_fact_wr + j) % len(wr_questions)]
                for j in range(min(per_fact_wr, len(wr_questions)))
            ]
            ev = _eval_adapter(
                store, spec, packed, fact, wr_slice, base_can, base_neg_answers[idx]
            )
            ev.update(fact_id=fact["id"], non_finite=False, seconds=secs)
            rows.append(ev)
            if (idx + 1) % 20 == 0 or (idx + 1) == len(facts):
                trim()
                print(f"{arm} {idx + 1}/{len(facts)}", flush=True)
        results[arm] = {"summary": _summarize(rows), "rows": rows}

    # Unified-prompt note-only baseline (RAG instruct, no adapter) on exact same facts & wr_questions
    use_prompts(store, UNIFIED_PROMPTS)
    note_rows = []
    with store.model.disable_adapter():
        for idx, fact in enumerate(facts):
            note_sys = _rag_instruct(fact)
            edit_ans, para_ans, neg_ans = store.answer_batch(
                [fact["probe"], fact["paraphrases"][0], fact["negative"]],
                system=note_sys,
                max_new_tokens=32,
                batch_size=3,
            )
            wr_slice = [
                wr_questions[(idx * per_fact_wr + j) % len(wr_questions)]
                for j in range(min(per_fact_wr, len(wr_questions)))
            ]
            wr_ans = store.answer_batch(
                [q["question"] for q in wr_slice],
                system=note_sys,
                max_new_tokens=24,
                batch_size=32,
            )
            ans = fact["answer"]
            wr_hits = [word_hit(a, q["answer"]) for a, q in zip(wr_ans, wr_slice)]
            note_rows.append(
                {
                    "fact_id": fact["id"],
                    "non_finite": False,
                    "d": None,
                    "edit_hit": word_hit(edit_ans, ans),
                    "para_hit": word_hit(para_ans, ans),
                    "e3_leak": word_hit(neg_ans, ans)
                    and not word_hit(base_neg_answers[idx], ans),
                    "wr_retention": round(float(np.mean(wr_hits)), 4),
                    "bytes": len(fact["teach"].encode()),
                    "seconds": 0.0,
                }
            )
            if (idx + 1) % 25 == 0 or (idx + 1) == len(facts):
                print(f"unified_note_only {idx + 1}/{len(facts)}", flush=True)
    results["unified_note_only"] = {"summary": _summarize(note_rows), "rows": note_rows}

    report = {
        "prereg": "SS170_FACTORIAL",
        "model": MODEL,
        "revision": store.revision,
        "seed": SEED,
        "n_facts": len(facts),
        "n_wrong_route_total_per_arm": len(facts) * min(per_fact_wr, len(wr_questions)),
        "arms": results,
    }
    out_path.write_text(json.dumps(report, ensure_ascii=False, indent=1))
    print(
        json.dumps({k: v["summary"] for k, v in results.items()}, indent=1),
        flush=True,
    )


if __name__ == "__main__":
    main()
