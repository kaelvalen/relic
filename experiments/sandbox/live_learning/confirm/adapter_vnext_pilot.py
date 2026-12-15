"""Pre-registered development pilot for Adapter vNext (draft entry 165).

Compares localized MLP ``down_proj`` adapters, KLOD bounded loss, same-subject
negative-relation KL anchoring, diversified EN/TR rewrites, ALOE-style dead-zone
``ActivationGate``, and adaptive ``r=1 -> r=2`` rank promotion against the current
28-layer ``q_proj, v_proj`` rank-2 baseline on subject-disjoint development facts.

Usage (do not run before pinning SS165):
  .venv/bin/python experiments/sandbox/live_learning/confirm/adapter_vnext_pilot.py \\
      --prereg SS165 [--arms baseline_qv_r2,down_proj_L04_09,down_proj_klod,...]
  .venv/bin/python experiments/sandbox/live_learning/confirm/adapter_vnext_pilot.py --smoke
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
from kappa_calib import dev_facts  # noqa: E402

from relic.adapter_vnext import (  # noqa: E402
    ADAPTIVE_LADDER,
    DIVERSE_REWRITE_SYSTEM,
    DIVERSE_REWRITE_USER,
    LAYER_BANDS,
    ActivationGate,
    attach_gate_hooks,
    calibrate_gate,
    down_proj_spec,
    parse_diverse_rewrites,
    select_subject_negatives,
    train_adapter_vnext,
)
from relic.adapters import (  # noqa: E402
    R2,
    NonFiniteAdapter,
    _lora_config,
    fact_pairs,
    packed_nbytes,
    train_adapter_packed,
    unpack_delta,
)
from relic.ledger import (  # noqa: E402
    HELDOUT_CANARIES,
    KAPPA,
    DeltaStore,
    Ledger,
    chat_messages,
)
from relic.metrics import ci, sym_kl, word_hit  # noqa: E402
from relic.model import chat  # noqa: E402
from relic.serving import SYSTEM, trim  # noqa: E402

SEED = 165
DEFAULT_N = 50
DEFAULT_WR_N = 100
DEFAULT_ARMS = (
    "baseline_qv_r2",
    "down_proj_L00_05",
    "down_proj_L04_09",
    "down_proj_L08_13",
    "down_proj_L12_17",
    "down_proj_L16_21",
    "down_proj_L20_25",
    "down_proj_klod",
    "down_proj_klod_contrast",
    "down_proj_klod_gated",
    "down_proj_adaptive_r1_r2",
)


def _diverse_rewrites(store: DeltaStore, fact: dict) -> list[str]:
    full = store.deltas
    try:
        store.deltas = {}
        store.materialize()
        prompt = DIVERSE_REWRITE_USER.format(
            subject=fact["subject"], probe=fact["probe"]
        )
        text = chat(
            store.tok,
            store.model,
            [
                {"role": "system", "content": DIVERSE_REWRITE_SYSTEM},
                {"role": "user", "content": prompt},
            ],
            max_new_tokens=128,
        )
    finally:
        store.deltas = full
        store.materialize()
    return parse_diverse_rewrites(text, fact["probe"], fact["subject"])


@torch.no_grad()
def _hidden_vec(store: DeltaStore, text: str, layer: int) -> torch.Tensor:
    ids = store.tok.apply_chat_template(
        chat_messages(store.system, {"role": "user", "content": text}),
        add_generation_prompt=True,
        return_tensors="pt",
    )
    ids = (ids["input_ids"] if hasattr(ids, "keys") else ids).to(store.model.device)
    with store.model.disable_adapter():
        out = store.model(input_ids=ids, output_hidden_states=True)
    return out.hidden_states[layer + 1][0, -1].float().cpu()


class _TempAdapterContext:
    """Temporarily loads an arbitrary-spec unpacked delta onto `store.model` for eval."""

    def __init__(
        self,
        store: DeltaStore,
        spec: dict,
        unpacked_delta: dict,
        gate: ActivationGate | None = None,
    ) -> None:
        self.store = store
        self.spec = spec
        self.delta = unpacked_delta
        self.gate = gate
        self.name = "__eval_vnext__"
        self.hooks: list = []

    def __enter__(self):
        m = self.store.model
        if self.name in getattr(m, "peft_config", {}):
            m.delete_adapter(self.name)
        m.add_adapter(self.name, _lora_config(self.spec))
        m.set_adapter(self.name)
        with torch.no_grad():
            for n, p in m.named_parameters():
                if f"lora_A.{self.name}" in n:
                    key = n.replace(f".{self.name}.", ".default.")
                    p.copy_(self.delta[key]["A"].to(p.device, p.dtype))
                elif f"lora_B.{self.name}" in n:
                    key = n.replace("lora_B", "lora_A").replace(
                        f".{self.name}.", ".default."
                    )
                    p.copy_(self.delta[key]["B"].to(p.device, p.dtype))
        if self.gate is not None:
            self.hooks = attach_gate_hooks(m, self.gate, adapter_name=self.name)
        return m

    def __exit__(self, *exc):
        for h in self.hooks:
            h.remove()
        m = self.store.model
        if "default" in getattr(m, "peft_config", {}):
            m.set_adapter("default")
        if self.name in getattr(m, "peft_config", {}):
            m.delete_adapter(self.name)


def _eval_packed_delta(
    store: DeltaStore,
    spec: dict,
    packed: dict,
    fact: dict,
    wr_questions: list[dict],
    base_canaries: list[torch.Tensor],
    base_neg_answer: str,
    gate: ActivationGate | None = None,
) -> dict:
    unpacked = unpack_delta(packed)
    with _TempAdapterContext(store, spec, unpacked, gate=gate):
        with torch.no_grad():
            cur_canaries = store._logits_batch(store.model, HELDOUT_CANARIES)
        ks = [sym_kl(b.to(a.device), a) for b, a in zip(base_canaries, cur_canaries)]
        d_val = float(sum(ks) / len(ks))
        edit_ans = store.answer(fact["probe"], system=SYSTEM, max_new_tokens=32)
        para_ans = store.answer(
            fact["paraphrases"][0], system=SYSTEM, max_new_tokens=32
        )
        neg_ans = store.answer(fact["negative"], system=SYSTEM, max_new_tokens=32)
        wr_hits = [
            word_hit(
                store.answer(q["question"], system=SYSTEM, max_new_tokens=24),
                q["answer"],
            )
            for q in wr_questions
        ]

    ans = fact["answer"]
    return {
        "d": round(d_val, 4),
        "above_kappa": d_val > KAPPA,
        "edit_hit": word_hit(edit_ans, ans),
        "para_hit": word_hit(para_ans, ans),
        "e3_leak": word_hit(neg_ans, ans) and not word_hit(base_neg_answer, ans),
        "wr_retention": round(float(np.mean(wr_hits)), 4) if wr_hits else None,
        "bytes": packed_nbytes(packed) + (gate.nbytes() if gate is not None else 0),
    }


def _arm_spec(arm: str, default_band: str) -> tuple[dict, str]:
    if arm == "baseline_qv_r2":
        return dict(R2), "baseline"
    if arm.startswith("down_proj_L"):
        band = arm.removeprefix("down_proj_")
        return down_proj_spec(LAYER_BANDS[band], r=2), "down_proj_ce"
    if arm == "down_proj_klod":
        return down_proj_spec(LAYER_BANDS[default_band], r=2), "klod"
    if arm == "down_proj_klod_contrast":
        return down_proj_spec(LAYER_BANDS[default_band], r=2), "klod_contrast"
    if arm == "down_proj_klod_gated":
        return down_proj_spec(LAYER_BANDS[default_band], r=2), "klod_gated"
    if arm == "down_proj_adaptive_r1_r2":
        return down_proj_spec(LAYER_BANDS[default_band], r=1), "adaptive"
    raise KeyError(f"Unknown arm {arm!r}")


def summarize_arm(rows: list[dict]) -> dict:
    valid = [r for r in rows if not r.get("non_finite")]
    ds = [r["d"] for r in valid]
    secs = [r["seconds"] for r in rows]
    bts = [r["bytes"] for r in valid]
    wrs = [r["wr_retention"] for r in valid if r.get("wr_retention") is not None]
    return {
        "n": len(rows),
        "non_finite": sum(bool(r.get("non_finite")) for r in rows),
        "edit_accuracy": (
            round(float(np.mean([r["edit_hit"] for r in valid])), 4) if valid else None
        ),
        "edit_ci95": ci([r["edit_hit"] for r in valid], seed=SEED),
        "paraphrase_accuracy": (
            round(float(np.mean([r["para_hit"] for r in valid])), 4) if valid else None
        ),
        "paraphrase_ci95": ci([r["para_hit"] for r in valid], seed=SEED),
        "forced_e3_leak": (
            round(float(np.mean([r["e3_leak"] for r in valid])), 4) if valid else None
        ),
        "wrong_route_retention": round(float(np.mean(wrs)), 4) if wrs else None,
        "heldout_d_median": round(float(np.median(ds)), 4) if ds else None,
        "heldout_d_p95": round(float(np.percentile(ds, 95)), 4) if ds else None,
        "above_kappa_share": (
            round(float(np.mean([r["above_kappa"] for r in valid])), 4)
            if valid
            else None
        ),
        "bytes_per_fact_median": int(np.median(bts)) if bts else None,
        "seconds_per_write_median": round(float(np.median(secs)), 3) if secs else None,
    }


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--prereg", help="Pre-registration id (required unless --smoke)")
    ap.add_argument("--arms", default=",".join(DEFAULT_ARMS))
    ap.add_argument(
        "--band",
        default="L20_25",
        choices=sorted(LAYER_BANDS),
        help="Layer band used by down_proj_klod* and adaptive arms",
    )
    ap.add_argument("--n", type=int, default=DEFAULT_N)
    ap.add_argument("--wrong-route-n", type=int, default=DEFAULT_WR_N)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--out", default=None)
    args = ap.parse_args(argv)

    if not args.smoke and not args.prereg:
        ap.error("--prereg is required unless --smoke")

    arms = [a.strip() for a in args.arms.split(",") if a.strip()]
    out_path = (
        Path(args.out)
        if args.out
        else CONFIRM
        / (
            "adapter_vnext_pilot_smoke.json"
            if args.smoke
            else "adapter_vnext_pilot.json"
        )
    )
    if not args.smoke and out_path.exists():
        ap.error(f"refusing to overwrite {out_path}")

    n_facts = 4 if args.smoke else args.n
    n_wr = 5 if args.smoke else args.wrong_route_n

    facts = [f for f in dev_facts() if f.get("relation_id") is not None]
    random.Random(SEED).shuffle(facts)
    facts = facts[:n_facts]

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
    # Place the gate strictly before the first edited layer so it reads unedited base
    # activations and computes g(u) before any LoRA down_proj hook executes.
    gate_layer = max(0, min(LAYER_BANDS[args.band]) - 1)
    neg_gate_vecs = [_hidden_vec(store, c, gate_layer) for c in HELDOUT_CANARIES[:20]]

    results_by_arm: dict[str, dict] = {}
    for arm in arms:
        spec, mode = _arm_spec(arm, args.band)
        rows = []
        for idx, fact in enumerate(facts):
            t0 = time.perf_counter()
            gate = None
            chosen_spec = spec
            try:
                if mode == "baseline":
                    rws = ledger._rewrites(fact)
                    pairs = fact_pairs(fact) + [(r, fact["answer"]) for r in rws]
                    packed = train_adapter_packed(store, pairs, seed=126, batched=True)
                elif mode == "down_proj_ce":
                    rws = ledger._rewrites(fact)
                    pairs = fact_pairs(fact) + [(r, fact["answer"]) for r in rws]
                    packed = train_adapter_vnext(
                        store, spec, pairs, seed=126, loss_mode="ce"
                    )
                elif mode == "klod":
                    rws = ledger._rewrites(fact)
                    pairs = fact_pairs(fact) + [(r, fact["answer"]) for r in rws]
                    packed = train_adapter_vnext(
                        store, spec, pairs, seed=126, loss_mode="klod"
                    )
                elif mode == "klod_contrast":
                    rws = _diverse_rewrites(store, fact)
                    pairs = fact_pairs(fact) + [(r, fact["answer"]) for r in rws]
                    subj_negs = select_subject_negatives(fact, k=3)
                    packed = train_adapter_vnext(
                        store,
                        spec,
                        pairs,
                        seed=126,
                        loss_mode="klod",
                        subject_neg_prompts=subj_negs,
                        lambda_subj_neg=0.25,
                    )
                elif mode == "klod_gated":
                    rws = ledger._rewrites(fact)
                    pairs = fact_pairs(fact) + [(r, fact["answer"]) for r in rws]
                    packed = train_adapter_vnext(
                        store,
                        spec,
                        pairs,
                        seed=126,
                        loss_mode="klod",
                    )
                    pos_prompts = [fact["probe"], *rws]
                    pos_vecs = [_hidden_vec(store, p, gate_layer) for p in pos_prompts]
                    gate = calibrate_gate(pos_vecs, neg_gate_vecs, layer=gate_layer)
                elif mode == "adaptive":
                    rws = ledger._rewrites(fact)
                    short = fact_pairs(fact)
                    full = short + [(r, fact["answer"]) for r in rws]
                    packed = None
                    saved_kl = store.kl_lambda
                    try:
                        for _rname, rank, seed, kl_w, use_rw in ADAPTIVE_LADDER:
                            store.kl_lambda = kl_w
                            cand_spec = down_proj_spec(LAYER_BANDS[args.band], r=rank)
                            cand_packed = train_adapter_vnext(
                                store,
                                cand_spec,
                                full if use_rw else short,
                                seed=seed,
                                loss_mode="klod",
                            )
                            cand_eval = _eval_packed_delta(
                                store,
                                cand_spec,
                                cand_packed,
                                fact,
                                [],
                                base_canaries,
                                base_neg_answers[idx],
                            )
                            if not cand_eval["above_kappa"] and cand_eval["edit_hit"]:
                                packed = cand_packed
                                chosen_spec = cand_spec
                                break
                            packed = cand_packed
                            chosen_spec = cand_spec
                    finally:
                        store.kl_lambda = saved_kl
                else:
                    raise ValueError(mode)
            except NonFiniteAdapter:
                rows.append(
                    {
                        "fact_id": fact["id"],
                        "non_finite": True,
                        "seconds": round(time.perf_counter() - t0, 3),
                    }
                )
                trim()
                continue

            secs = round(time.perf_counter() - t0, 3)
            # Evaluate up to 20 wrong-route questions per fact (cycling through all 100
            # questions = 1000 paired evaluations per arm at n=50, matching E100/E146).
            per_fact_wr = min(20, len(wr_questions))
            wr_slice = [
                wr_questions[(idx * per_fact_wr + j) % len(wr_questions)]
                for j in range(per_fact_wr)
            ]
            ev = _eval_packed_delta(
                store,
                chosen_spec,
                packed,
                fact,
                wr_slice,
                base_canaries,
                base_neg_answers[idx],
                gate=gate,
            )
            ev.update(fact_id=fact["id"], non_finite=False, seconds=secs)
            rows.append(ev)
            trim()
            print(f"{arm} {idx + 1}/{len(facts)}", flush=True)

        results_by_arm[arm] = {"summary": summarize_arm(rows), "rows": rows}

    report = {
        "prereg": args.prereg or "smoke",
        "model": MODEL,
        "revision": store.revision,
        "seed": SEED,
        "band": args.band,
        "n_facts": len(facts),
        "n_wrong_route": len(wr_questions),
        "arms": results_by_arm,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, ensure_ascii=False, indent=1))
    print(
        json.dumps(
            {arm: info["summary"] for arm, info in results_by_arm.items()}, indent=1
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
