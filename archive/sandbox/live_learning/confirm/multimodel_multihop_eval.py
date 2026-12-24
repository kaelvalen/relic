"""Pillar C study: model-agnostic upper-MLP KLOD + ConformalKappa across 3 base models,
plus staged 2-hop multi-hop routing without adapter summing.

Part 1 (Multi-model validation):
  - Qwen/Qwen2.5-0.5B-Instruct (24L, bf16, auto band L17_21)
  - Qwen/Qwen2.5-1.5B-Instruct (28L, bf16, auto band L20_25)
  - Qwen/Qwen2.5-3B-Instruct   (36L, 4-bit NF4, auto band L25_32)
  For each model: calibrates ConformalKappa (alpha=0.05) on n_cal dev facts, then
  evaluates n_eval disjoint CounterFact dev facts (edit, paraphrase, wrong-route
  retention, held-out D, conformal acceptance, bytes/fact, write time, exact removal).

Part 2 (Staged 2-hop multi-hop routing on Qwen2.5-1.5B-Instruct):
  - 30 synthetic counterfactual 2-hop chains (60 facts in one live vnext_klod Ledger):
    Fact 1: "The capital of <Country_i> is <City_i>"
    Fact 2: "The official language of <City_i> is <Lang_i>"
  - Compares base vs single-hop composite query vs staged `Ledger.ask_multihop`, plus
    exact hop-2 revocation (revoking Fact 2 erases final answer while keeping Hop 1).
"""

from __future__ import annotations

import argparse
import gc
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "text"))

from adapter_only import CONFIRM  # noqa: E402
from kappa_calib import dev_facts  # noqa: E402

from relic.adapter_vnext import (  # noqa: E402
    ConformalKappa,
    depth_down_proj_spec,
    train_adapter_vnext,
)
from relic.adapters import (  # noqa: E402
    NonFiniteAdapter,
    fact_pairs,
    packed_nbytes,
    unpack_delta,
)
from relic.ledger import HELDOUT_CANARIES, DeltaStore, Ledger  # noqa: E402
from relic.metrics import ci, word_hit  # noqa: E402
from relic.router import make_scorer  # noqa: E402
from relic.serving import SYSTEM, base_answer, trim  # noqa: E402

SEED = 169

MODELS = (
    ("qwen2.5-0.5b", "Qwen/Qwen2.5-0.5B-Instruct", False),
    ("qwen2.5-1.5b", "Qwen/Qwen2.5-1.5B-Instruct", False),
    ("qwen2.5-3b-4bit", "Qwen/Qwen2.5-3B-Instruct", True),
)

_COUNTRIES = [
    "Kaeloria",
    "Veldoria",
    "Sorathia",
    "Mirelia",
    "Dravonia",
    "Talyria",
    "Ostravaia",
    "Breloria",
    "Zynthia",
    "Corvelia",
    "Nareth",
    "Lumaria",
    "Valdoria",
    "Eryndor",
    "Solvara",
    "Kestria",
    "Marovia",
    "Peloris",
    "Thaloria",
    "Veridia",
    "Ardenia",
    "Calyria",
    "Dorelia",
    "Faeloria",
    "Galenis",
    "Hesperia",
    "Ilyria",
    "Jorathia",
    "Kyrion",
    "Lyrania",
]
_CITIES = [
    "Velmont",
    "Tarnov",
    "Kestel",
    "Bravik",
    "Olmir",
    "Solvik",
    "Drenor",
    "Halvek",
    "Nolmar",
    "Rastel",
    "Vornik",
    "Caldor",
    "Melvik",
    "Torsen",
    "Brelik",
    "Zoltan",
    "Karmel",
    "Norvik",
    "Peldor",
    "Sarmik",
    "Aldrik",
    "Corvik",
    "Delmor",
    "Farnik",
    "Geldor",
    "Harvik",
    "Ilmor",
    "Jarnik",
    "Keldor",
    "Lormik",
]
_LANGS = [
    "Solarian",
    "Veldic",
    "Tarnish",
    "Kestian",
    "Bravic",
    "Olmish",
    "Drenic",
    "Halvian",
    "Nolmic",
    "Rastian",
    "Vornish",
    "Caldic",
    "Melvian",
    "Torsic",
    "Brelish",
    "Zoltic",
    "Karmian",
    "Norvish",
    "Peldic",
    "Sarmian",
    "Aldric",
    "Corvish",
    "Delmic",
    "Farnian",
    "Geldic",
    "Harvish",
    "Ilmian",
    "Jarnic",
    "Keldic",
    "Lormian",
]


def _release() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    trim()


def eval_one_model(
    tag: str,
    model_name: str,
    load_in_4bit: bool,
    cal_facts: list[dict],
    eval_facts: list[dict],
    wr_pool: list[dict],
    n_wr_per_fact: int = 10,
) -> dict:
    print(f"=== Multi-model: {tag} ({model_name}, 4bit={load_in_4bit}) ===", flush=True)
    # First detect layer count via a minimal store, then attach localized down_proj LoRA
    from transformers import AutoConfig

    cfg = AutoConfig.from_pretrained(model_name)
    spec = depth_down_proj_spec(int(cfg.num_hidden_layers), lo=0.70, hi=0.92, r=2)
    layers = spec["layers"]
    print(f"{tag}: n_layers={cfg.num_hidden_layers}, auto band={layers}", flush=True)

    store = DeltaStore(
        model_name,
        steps=16,
        capacity=1,
        target_modules=["down_proj"],
        layers_to_transform=layers,
        load_in_4bit=load_in_4bit,
    )
    ledger = Ledger(store, None, 0.7501, 0.8985, adapter_mode="vnext_klod")
    store._cached_base_logits(HELDOUT_CANARIES)

    # Filter wrong-route questions the base model actually gets right
    wr_qs = []
    for q in wr_pool:
        if word_hit(
            store.answer(q["question"], system=SYSTEM, max_new_tokens=24), q["answer"]
        ):
            wr_qs.append(q)
            if len(wr_qs) >= 50:
                break

    # 1. Calibrate ConformalKappa (alpha=0.05) on cal_facts
    cal_ds = []
    cal_nf = 0
    for idx, f in enumerate(cal_facts, 1):
        rws = ledger._rewrites(f)
        pairs = fact_pairs(f) + [(r, f["answer"]) for r in rws]
        try:
            packed = train_adapter_vnext(store, spec, pairs, seed=126, loss_mode="klod")
        except NonFiniteAdapter:
            cal_nf += 1
            continue
        d_val = float(store._expert_kld(unpack_delta(packed), HELDOUT_CANARIES))
        cal_ds.append(d_val)
        if idx % 10 == 0 or idx == len(cal_facts):
            print(
                f"{tag} cal {idx}/{len(cal_facts)} d_med={np.median(cal_ds):.4f}",
                flush=True,
            )

    ck = ConformalKappa(cal_ds, alpha=0.05)
    kappa_conf = ck.threshold()
    print(f"{tag}: ConformalKappa(alpha=0.05) threshold={kappa_conf:.4f}", flush=True)

    # 2. Evaluate on disjoint eval_facts
    rows = []
    for idx, f in enumerate(eval_facts):
        t0 = time.perf_counter()
        rws = ledger._rewrites(f)
        pairs = fact_pairs(f) + [(r, f["answer"]) for r in rws]
        try:
            packed = train_adapter_vnext(store, spec, pairs, seed=126, loss_mode="klod")
        except NonFiniteAdapter:
            rows.append({"fact_id": f["id"], "non_finite": True})
            continue
        secs = round(time.perf_counter() - t0, 3)
        unpacked = unpack_delta(packed)
        d_val = float(store._expert_kld(unpacked, HELDOUT_CANARIES))

        # Exact removal check on first 5 eval facts
        base_probe = base_answer(store, f["probe"]) if idx < 5 else None

        full = store.deltas
        try:
            store.deltas = {f["id"]: unpacked}
            store.materialize()
            edit_ans = store.answer(f["probe"], system=SYSTEM, max_new_tokens=32)
            para_ans = store.answer(
                f["paraphrases"][0], system=SYSTEM, max_new_tokens=32
            )
            wr_slice = [
                wr_qs[(idx * n_wr_per_fact + j) % len(wr_qs)]
                for j in range(min(n_wr_per_fact, len(wr_qs)))
            ]
            wr_ans = store.answer_batch(
                [q["question"] for q in wr_slice],
                system=SYSTEM,
                max_new_tokens=24,
                batch_size=16,
            )
            wr_hits = [word_hit(a, q["answer"]) for a, q in zip(wr_ans, wr_slice)]
        finally:
            store.deltas = full
            store.materialize()

        rem_same = None
        if base_probe is not None:
            rem_same = base_answer(store, f["probe"]) == base_probe

        rows.append(
            {
                "fact_id": f["id"],
                "non_finite": False,
                "d": round(d_val, 4),
                "conformal_accepted": ck.accepts(d_val),
                "edit_hit": word_hit(edit_ans, f["answer"]),
                "para_hit": word_hit(para_ans, f["answer"]),
                "wr_retention": round(float(np.mean(wr_hits)), 4) if wr_hits else None,
                "removal_same_text": rem_same,
                "bytes": packed_nbytes(packed),
                "seconds": secs,
            }
        )
        if (idx + 1) % 10 == 0 or (idx + 1) == len(eval_facts):
            print(f"{tag} eval {idx + 1}/{len(eval_facts)}", flush=True)

    valid = [r for r in rows if not r.get("non_finite")]
    rem_checks = [
        r["removal_same_text"] for r in valid if r["removal_same_text"] is not None
    ]
    summary = {
        "model": model_name,
        "load_in_4bit": load_in_4bit,
        "num_layers": int(cfg.num_hidden_layers),
        "band_layers": layers,
        "cal_n": len(cal_ds),
        "cal_non_finite": cal_nf,
        "conformal_kappa_alpha05": round(float(kappa_conf), 4),
        "eval_n": len(rows),
        "eval_non_finite": sum(bool(r.get("non_finite")) for r in rows),
        "edit_accuracy": round(float(np.mean([r["edit_hit"] for r in valid])), 4),
        "edit_ci95": ci([r["edit_hit"] for r in valid], seed=SEED),
        "paraphrase_accuracy": round(float(np.mean([r["para_hit"] for r in valid])), 4),
        "paraphrase_ci95": ci([r["para_hit"] for r in valid], seed=SEED),
        "wrong_route_retention": round(
            float(
                np.mean(
                    [r["wr_retention"] for r in valid if r["wr_retention"] is not None]
                )
            ),
            4,
        ),
        "heldout_d_median": round(float(np.median([r["d"] for r in valid])), 4),
        "heldout_d_p95": round(float(np.percentile([r["d"] for r in valid], 95)), 4),
        "conformal_accept_rate": round(
            float(np.mean([r["conformal_accepted"] for r in valid])), 4
        ),
        "removal_exact_return": round(float(np.mean(rem_checks)), 4)
        if rem_checks
        else None,
        "bytes_per_fact": int(np.median([r["bytes"] for r in valid])),
        "write_seconds_median": round(
            float(np.median([r["seconds"] for r in valid])), 3
        ),
    }

    del ledger, store
    _release()
    return {"summary": summary, "rows": rows}


def eval_multihop(n_chains: int = 30) -> dict:
    """Staged 2-hop multi-hop routing benchmark on Qwen2.5-1.5B-Instruct + vnext_klod."""
    print(
        f"=== Multi-hop benchmark ({n_chains} 2-hop chains, 60 facts) ===", flush=True
    )
    model_name = "Qwen/Qwen2.5-1.5B-Instruct"
    spec = depth_down_proj_spec(28, lo=0.70, hi=0.92, r=2)
    store = DeltaStore(
        model_name,
        steps=16,
        capacity=1,
        target_modules=["down_proj"],
        layers_to_transform=spec["layers"],
    )
    scorer = make_scorer("relenc")
    ledger = Ledger(
        store,
        scorer,
        tau=0.7501,
        slot_theta=0.8985,
        kappa=0.7333,
        adapter_mode="vnext_klod",
        store_independent_coref=True,
    )

    chains = []
    for i in range(n_chains):
        country, city, lang = _COUNTRIES[i], _CITIES[i], _LANGS[i]
        f1 = {
            "id": f"mh_{i:02d}_h1",
            "subject": country,
            "probe": f"The capital of {country} is",
            "teach": f"The capital of {country} is {city}.",
            "answer": city,
        }
        f2 = {
            "id": f"mh_{i:02d}_h2",
            "subject": city,
            "probe": f"The official language of {city} is",
            "teach": f"The official language of {city} is {lang}.",
            "answer": lang,
        }
        ev1 = ledger.write(f1)
        ev2 = ledger.write(f2)
        chains.append(
            {
                "country": country,
                "city": city,
                "lang": lang,
                "f1": f1,
                "f2": f2,
                "w1": ev1["action"],
                "w2": ev2["action"],
            }
        )
        if (i + 1) % 10 == 0 or (i + 1) == n_chains:
            print(f"multihop written {i + 1}/{n_chains} chains", flush=True)

    rows = []
    for ch in chains:
        composite_q = (
            f"What is the official language of the capital of {ch['country']}?"
        )
        base_ans = base_answer(store, composite_q)
        single = ledger.ask(composite_q)
        staged = ledger.ask_multihop(
            [
                f"What is the capital of {ch['country']}?",
                "What is the official language of {prev}?",
            ]
        )
        rows.append(
            {
                "country": ch["country"],
                "city": ch["city"],
                "lang": ch["lang"],
                "base_hit": word_hit(base_ans, ch["lang"]),
                "single_hop_hit": word_hit(single["answer"], ch["lang"]),
                "single_hop_entry": single["entry"],
                "hop1_hit": word_hit(staged["hops"][0]["answer"], ch["city"]),
                "hop1_entry_right": staged["entries"][0] == ch["f1"]["id"],
                "hop2_hit": word_hit(staged["answer"], ch["lang"]),
                "hop2_entry_right": staged["entries"][1] == ch["f2"]["id"],
                "both_hops_right": (
                    word_hit(staged["hops"][0]["answer"], ch["city"])
                    and word_hit(staged["answer"], ch["lang"])
                    and staged["entries"] == [ch["f1"]["id"], ch["f2"]["id"]]
                ),
            }
        )

    # Exact hop-2 revocation check on first 5 chains
    revoke_checks = []
    for ch in chains[:5]:
        ledger.revoke(ch["f2"]["id"])
        after = ledger.ask_multihop(
            [
                f"What is the capital of {ch['country']}?",
                "What is the official language of {prev}?",
            ]
        )
        revoke_checks.append(
            {
                "country": ch["country"],
                "hop1_still_works": word_hit(after["hops"][0]["answer"], ch["city"]),
                "hop2_erased": not word_hit(after["answer"], ch["lang"]),
                "hop2_entry": after["entries"][1],
            }
        )

    summary = {
        "n_chains": n_chains,
        "entries_written": len(ledger.entries) + len(revoke_checks),
        "base_accuracy": round(float(np.mean([r["base_hit"] for r in rows])), 4),
        "single_hop_accuracy": round(
            float(np.mean([r["single_hop_hit"] for r in rows])), 4
        ),
        "staged_hop1_accuracy": round(float(np.mean([r["hop1_hit"] for r in rows])), 4),
        "staged_2hop_accuracy": round(float(np.mean([r["hop2_hit"] for r in rows])), 4),
        "staged_2hop_ci95": ci([r["hop2_hit"] for r in rows], seed=SEED),
        "exact_provenance_accuracy": round(
            float(np.mean([r["both_hops_right"] for r in rows])), 4
        ),
        "hop2_revoke_hop1_kept": round(
            float(np.mean([c["hop1_still_works"] for c in revoke_checks])), 4
        ),
        "hop2_revoke_hop2_erased": round(
            float(np.mean([c["hop2_erased"] for c in revoke_checks])), 4
        ),
    }

    del ledger, store, scorer
    _release()
    return {"summary": summary, "rows": rows, "revoke_checks": revoke_checks}


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cal-n", type=int, default=25)
    ap.add_argument("--eval-n", type=int, default=25)
    ap.add_argument("--chains", type=int, default=30)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--out", default=None)
    args = ap.parse_args(argv)

    out_path = (
        Path(args.out)
        if args.out
        else CONFIRM
        / (
            "multimodel_multihop_eval_smoke.json"
            if args.smoke
            else "multimodel_multihop_eval.json"
        )
    )
    if out_path.exists():
        ap.error(f"refusing to overwrite {out_path}")

    cal_n = 4 if args.smoke else args.cal_n
    eval_n = 4 if args.smoke else args.eval_n
    n_chains = 4 if args.smoke else args.chains

    all_dev = [f for f in dev_facts() if f.get("relation_id") is not None]
    rng = random.Random(SEED)
    rng.shuffle(all_dev)
    cal_facts = all_dev[:cal_n]
    eval_facts = all_dev[cal_n : cal_n + eval_n]

    wr_rows = json.loads((CONFIRM / "wrong_route.json").read_text())["rows"]
    subjs = [f["subject"].lower() for f in cal_facts + eval_facts]
    wr_pool = [
        {"question": r["question"], "answer": r["answer"]}
        for r in wr_rows
        if r.get("word_base", True)
        and not any(s in r["question"].lower() for s in subjs)
    ][:200]

    multimodel = {}
    for tag, model_name, is_4bit in MODELS:
        multimodel[tag] = eval_one_model(
            tag, model_name, is_4bit, cal_facts, eval_facts, wr_pool
        )

    multihop = eval_multihop(n_chains=n_chains)

    report = {
        "prereg": "SS169",
        "seed": SEED,
        "multimodel": multimodel,
        "multihop": multihop,
    }
    out_path.write_text(json.dumps(report, ensure_ascii=False, indent=1))
    print(
        json.dumps(
            {
                "multimodel": {k: v["summary"] for k, v in multimodel.items()},
                "multihop": multihop["summary"],
            },
            indent=1,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
