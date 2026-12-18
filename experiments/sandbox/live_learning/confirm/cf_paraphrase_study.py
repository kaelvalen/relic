"""Pillar B study: closing CounterFact no-note paraphrase gap under localized down_proj + KLOD.

Compares 5 targeted ablations on n=50 subject-disjoint CounterFact dev facts (+ 1000
cycled wrong-route evaluations at 24 tokens):
  1. klod_L20_25_base     : E165/E162 baseline (L20_25, r=2, alpha=0.85, steps=16, 3 rewrites)
  2. klod_L20_25_synrw    : L20_25, r=2, alpha=0.85, steps=16, 5 syntactically diverse EN rewrites
  3. klod_L20_25_a92_s24  : L20_25, r=2, alpha=0.92, steps=24, 5 syntactically diverse EN rewrites
  4. klod_L18_25_a92_s24  : L18_25 (8 layers, 192 KB), r=2, alpha=0.92, steps=24, 5 EN rewrites
  5. klod_L20_25_r4_a92   : L20_25, r=4 (268 KB), alpha=0.92, steps=20, 5 EN rewrites
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "text"))

from adapter_only import CONFIRM, MODEL  # noqa: E402
from adapter_vnext_pilot import _eval_packed_delta, summarize_arm  # noqa: E402
from kappa_calib import dev_facts  # noqa: E402

from relic.adapter_vnext import (  # noqa: E402
    SYNTACTIC_REWRITE_SYSTEM,
    SYNTACTIC_REWRITE_USER,
    down_proj_spec,
    parse_diverse_rewrites,
    train_adapter_vnext,
)
from relic.adapters import NonFiniteAdapter, fact_pairs  # noqa: E402
from relic.ledger import HELDOUT_CANARIES, DeltaStore, Ledger  # noqa: E402
from relic.metrics import word_hit  # noqa: E402
from relic.model import chat  # noqa: E402
from relic.serving import SYSTEM, trim  # noqa: E402

SEED = 168
L20_25 = list(range(20, 26))
L18_25 = list(range(18, 26))

CONFIGS = (
    ("klod_L20_25_base", L20_25, 2, 0.85, 16, False),
    ("klod_L20_25_synrw", L20_25, 2, 0.85, 16, True),
    ("klod_L20_25_a92_s24", L20_25, 2, 0.92, 24, True),
    ("klod_L18_25_a92_s24", L18_25, 2, 0.92, 24, True),
    ("klod_L20_25_r4_a92", L20_25, 4, 0.92, 20, True),
)


def _syntactic_rewrites(store: DeltaStore, fact: dict) -> list[str]:
    prompt = SYNTACTIC_REWRITE_USER.format(subject=fact["subject"], probe=fact["probe"])
    messages = [
        {"role": "system", "content": SYNTACTIC_REWRITE_SYSTEM},
        {"role": "user", "content": prompt},
    ]
    with store.model.disable_adapter():
        text = chat(store.tok, store.model, messages, max_new_tokens=160)
    return parse_diverse_rewrites(text, fact["probe"], fact["subject"], limit=5)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--n", type=int, default=50)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--out", default=None)
    args = ap.parse_args(argv)

    out_path = (
        Path(args.out)
        if args.out
        else CONFIRM
        / (
            "cf_paraphrase_study_smoke.json"
            if args.smoke
            else "cf_paraphrase_study.json"
        )
    )
    if out_path.exists():
        ap.error(f"refusing to overwrite {out_path}")

    n_facts = 4 if args.smoke else args.n
    n_wr = 10 if args.smoke else 100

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
    base_canaries = store._cached_base_logits(HELDOUT_CANARIES)

    wr_questions = []
    for q in wr_pool:
        if word_hit(store.answer(q["question"], system=SYSTEM), q["answer"]):
            wr_questions.append(q)
            if len(wr_questions) >= n_wr:
                break

    base_neg_answers = [store.answer(f["negative"], system=SYSTEM) for f in facts]

    # Cache both rewrite sets once so every arm gets identical rewrites cleanly
    std_rws = [ledger._rewrites(f) for f in facts]
    syn_rws = [_syntactic_rewrites(store, f) for f in facts]
    print(
        f"Prepared {len(facts)} facts: mean std_rw={np.mean([len(x) for x in std_rws]):.2f}, "
        f"syn_rw={np.mean([len(x) for x in syn_rws]):.2f}",
        flush=True,
    )

    results = {}
    orig_steps = store.steps
    for name, layers, r, alpha, steps, use_syn in CONFIGS:
        spec = down_proj_spec(layers, r=r)
        store.steps = steps
        rows = []
        for idx, fact in enumerate(facts):
            t0 = time.perf_counter()
            rws = syn_rws[idx] if use_syn else std_rws[idx]
            pairs = fact_pairs(fact) + [(rw, fact["answer"]) for rw in rws]
            try:
                packed = train_adapter_vnext(
                    store,
                    spec,
                    pairs,
                    seed=126,
                    loss_mode="klod",
                    alpha=alpha,
                )
            except NonFiniteAdapter:
                rows.append(
                    {
                        "fact_id": fact["id"],
                        "non_finite": True,
                        "seconds": round(time.perf_counter() - t0, 3),
                    }
                )
                continue
            secs = round(time.perf_counter() - t0, 3)
            per_fact_wr = min(20, len(wr_questions))
            wr_slice = [
                wr_questions[(idx * per_fact_wr + j) % len(wr_questions)]
                for j in range(per_fact_wr)
            ]
            ev = _eval_packed_delta(
                store,
                spec,
                packed,
                fact,
                wr_slice,
                base_canaries,
                base_neg_answers[idx],
            )
            ev.update(fact_id=fact["id"], non_finite=False, seconds=secs)
            rows.append(ev)
            if (idx + 1) % 10 == 0 or (idx + 1) == len(facts):
                trim()
                print(f"{name} {idx + 1}/{len(facts)}", flush=True)
        results[name] = {"summary": summarize_arm(rows), "rows": rows}
    store.steps = orig_steps

    report = {
        "prereg": "SS168",
        "model": MODEL,
        "revision": store.revision,
        "seed": SEED,
        "n_facts": len(facts),
        "n_wrong_route": len(wr_questions),
        "arms": results,
    }
    out_path.write_text(json.dumps(report, ensure_ascii=False, indent=1))
    print(
        json.dumps({k: v["summary"] for k, v in results.items()}, indent=1),
        flush=True,
    )


if __name__ == "__main__":
    main()
