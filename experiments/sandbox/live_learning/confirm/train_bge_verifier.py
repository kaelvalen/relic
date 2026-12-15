"""E164 Phase-2 contingency: offline LoRA fine-tune of BAAI/bge-reranker-v2-m3 on
subject-disjoint SS76 data (11 CounterFact relations held out).

Excludes every subject in the main test stores (CounterFact/zsRE N=1000), the dev split,
E137's fresh draw (seed 136), and BMIKE-53, and holds out the exact 11 CounterFact
relations of SS76. Training pairs use the exact deploy format of ``format_fact_text``.

Usage:
  .venv/bin/python experiments/sandbox/live_learning/confirm/train_bge_verifier.py
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from peft import LoraConfig, TaskType, get_peft_model
from transformers import AutoModelForSequenceClassification, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "text"))

from adapter_only import CONFIRM, draw_facts  # noqa: E402
from external import adapt_zsre  # noqa: E402
from router_v4_calibrate import _templates_by_relation, build_dev  # noqa: E402
from train_relation_encoder import N_CF, N_HELDOUT, N_ZS, SEED  # noqa: E402

from relic.router import find_subject  # noqa: E402
from relic.verifier import format_fact_text  # noqa: E402

BASE_MODEL = "BAAI/bge-reranker-v2-m3"
OUT_DIR = CONFIRM / "bge_m3_ss76_ft"


def build_training_pairs(seed: int = SEED) -> tuple[list[tuple[str, str, float]], dict]:
    """Build strictly subject- and relation-disjoint (query, fact_text, label) pairs."""
    raw_cf = json.loads((CONFIRM / "raw/counterfact.json").read_text())
    raw_zs = json.loads((CONFIRM / "raw/zsre.json").read_text())
    bmike = json.loads((CONFIRM / "raw/bmike_counterfact_tr.json").read_text())

    tests = [
        json.loads((CONFIRM / f).read_text())["facts"]
        for f in ("external_counterfact_n1000.json", "external_zsre_n1000.json")
    ]
    test_subjects = {f["subject"] for fs in tests for f in fs}
    dev = build_dev(raw_cf, raw_zs, test_subjects)
    dev_subjects = {f["subject"] for f in dev}

    # Exclude E126 + E137 fresh subjects and BMIKE-53 subjects too
    seen_e126 = {f["subject"] for fs in draw_facts(150)[0].values() for f in fs}
    fresh_sets, _, _ = draw_facts(400, seed=136, exclude=seen_e126)
    fresh_subjects = {f["subject"] for fs in fresh_sets.values() for f in fs}
    bmike_subjects = {
        x["en"]["subject"] for x in bmike if isinstance(x.get("en"), dict)
    } | {x["tr"]["subject"] for x in bmike if isinstance(x.get("tr"), dict)}

    excluded = (
        test_subjects | dev_subjects | seen_e126 | fresh_subjects | bmike_subjects
    )

    # Exact SS76 held-out relations
    rng = random.Random(seed)
    by_relation = _templates_by_relation(raw_cf)
    relations = sorted(by_relation)
    heldout = sorted(rng.sample(relations, N_HELDOUT))
    train_rel = [r for r in relations if r not in heldout]

    def neg_query(subject: str, relation: str | None) -> str:
        r2 = rng.choice([r for r in train_rel if r != relation])
        return rng.choice(by_relation[r2]).replace("{}", subject)

    cf_records = [
        r
        for r in raw_cf
        if r["requested_rewrite"]["relation_id"] in train_rel
        and r["requested_rewrite"]["subject"] not in excluded
    ]
    rng.shuffle(cf_records)

    pairs: list[tuple[str, str, float]] = []
    seen: set[str] = set()
    n_cf = 0
    for r in cf_records:
        rw = r["requested_rewrite"]
        subject = rw["subject"]
        if subject in seen or n_cf == N_CF:
            continue
        seen.add(subject)
        probe = rw["prompt"].replace("{}", subject)
        answer = rw["target_new"]["str"]
        entry = {
            "subject": subject,
            "probe": probe,
            "teach": f"{probe} {answer}",
            "answer": answer,
        }
        fact_text = format_fact_text(entry)
        pairs.append((probe, fact_text, 1.0))
        pairs.append((neg_query(subject, rw["relation_id"]), fact_text, 0.0))
        for p in r.get("paraphrase_prompts", []):
            if find_subject(p, subject):
                pairs.append((p, fact_text, 1.0))
                pairs.append((neg_query(subject, rw["relation_id"]), fact_text, 0.0))
        n_cf += 1

    zs_facts = [
        f for f in (adapt_zsre(x) for x in raw_zs) if f and f["subject"] not in excluded
    ]
    rng.shuffle(zs_facts)
    n_zs = 0
    for f in zs_facts:
        if f["subject"] in seen or n_zs == N_ZS:
            continue
        if not find_subject(f["paraphrase"], f["subject"]):
            continue
        seen.add(f["subject"])
        fact_text = format_fact_text(f)
        pairs.append((f["probe"], fact_text, 1.0))
        pairs.append((neg_query(f["subject"], None), fact_text, 0.0))
        pairs.append((f["paraphrase"], fact_text, 1.0))
        pairs.append((neg_query(f["subject"], None), fact_text, 0.0))
        n_zs += 1

    rng.shuffle(pairs)
    meta = {
        "seed": seed,
        "base_model": BASE_MODEL,
        "n_cf": n_cf,
        "n_zs": n_zs,
        "n_pairs": len(pairs),
        "heldout_relations": heldout,
        "excluded_subjects": len(excluded),
    }
    return pairs, meta


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default=str(OUT_DIR))
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--lora-r", type=int, default=8)
    ap.add_argument("--max-length", type=int, default=256)
    args = ap.parse_args(argv)

    t0 = time.perf_counter()
    pairs, meta = build_training_pairs(SEED)
    print(
        f"Built {len(pairs)} pairs (CF={meta['n_cf']}, zsRE={meta['n_zs']})", flush=True
    )

    torch.manual_seed(SEED)
    tok = AutoTokenizer.from_pretrained(BASE_MODEL)
    base = AutoModelForSequenceClassification.from_pretrained(
        BASE_MODEL, dtype=torch.bfloat16
    ).to("cuda")
    lora_cfg = LoraConfig(
        task_type=TaskType.SEQ_CLS,
        r=args.lora_r,
        lora_alpha=2 * args.lora_r,
        lora_dropout=0.05,
        target_modules=["query", "key", "value"],
    )
    model = get_peft_model(base, lora_cfg)
    model.train()

    opt = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=args.lr,
        weight_decay=0.01,
    )
    total_steps = max(1, math.ceil(len(pairs) / args.batch_size) * args.epochs)
    warmup = max(1, int(0.08 * total_steps))

    def lr_lambda(step: int) -> float:
        if step < warmup:
            return float(step + 1) / float(warmup)
        progress = float(step - warmup) / float(max(1, total_steps - warmup))
        return 0.5 * (1.0 + math.cos(math.pi * progress))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)

    step = 0
    last_loss = 0.0
    for ep in range(args.epochs):
        rng = random.Random(SEED + ep)
        order = list(range(len(pairs)))
        rng.shuffle(order)
        for start in range(0, len(order), args.batch_size):
            idx = order[start : start + args.batch_size]
            qs = [pairs[i][0] for i in idx]
            ds = [pairs[i][1] for i in idx]
            ys = torch.tensor(
                [pairs[i][2] for i in idx], dtype=torch.float32, device="cuda"
            )
            enc = tok(
                qs,
                ds,
                padding=True,
                truncation=True,
                max_length=args.max_length,
                return_tensors="pt",
            )
            enc = {k: v.to("cuda") for k, v in enc.items()}
            logits = model(**enc).logits.squeeze(-1).float()
            loss = F.binary_cross_entropy_with_logits(logits, ys)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            opt.zero_grad()
            step += 1
            last_loss = float(loss.detach().item())
            if step % 100 == 0 or step == total_steps:
                print(
                    f"step {step}/{total_steps} loss={last_loss:.4f} elapsed={time.perf_counter()-t0:.1f}s",
                    flush=True,
                )

    model.eval()
    merged = model.merge_and_unload()
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    merged.save_pretrained(out_dir)
    tok.save_pretrained(out_dir)
    meta.update(
        steps=step,
        last_loss=round(last_loss, 4),
        seconds=round(time.perf_counter() - t0, 2),
        lora_r=args.lora_r,
        lr=args.lr,
        epochs=args.epochs,
    )
    (out_dir / "train_meta.json").write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta, indent=2), flush=True)


if __name__ == "__main__":
    main()
