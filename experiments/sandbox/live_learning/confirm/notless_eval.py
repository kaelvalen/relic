"""SS145: the readings of the main tables on the default store, built by `Ledger.write`.

.venv/bin/python experiments/sandbox/live_learning/confirm/notless_eval.py --dataset counterfact [--smoke]
.venv/bin/python experiments/sandbox/live_learning/confirm/notless_eval.py --report

--system legacy (the default) is the system of entry 146: LEGACY_PROMPTS, and an update
drops the entry it replaces. --system current is the ledger after CHANGES.md items 1 to 5.
--facts fresh reads the E137 draw (seed 136, 400 per dataset) instead of the main stores.
Any run other than --facts main --system legacy needs --prereg, the entry that pins it.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "text"))

import torch  # noqa: E402
from adapter_only import CONFIRM, MODEL, draw_facts  # noqa: E402
from alias_eval import pronoun_form  # noqa: E402
from general_eval import letter, prompt  # noqa: E402
from locality_eval import match_raw, other_relation_prompts  # noqa: E402
from wrong_route import paired  # noqa: E402

from relic.adapters import narrow, pad  # noqa: E402
from relic.ledger import (  # noqa: E402
    KAPPA,
    LEGACY_PROMPTS,
    DeltaStore,
    Ledger,
    use_prompts,
)
from relic.metrics import hit, word_hit  # noqa: E402
from relic.router import (
    RELATION_TAU,
    RouterV7,
    make_scorer,
    resolve_reference,
)  # noqa: E402
from relic.serving import SYSTEM, base_answer, serve_expert, trim  # noqa: E402

SEED = 145
THETA, SLOT = 0.7501, 0.8985
PART = 50
OLD_TOKENS = 24  # the saved evaluations of the main stores generated this many
FILES = {
    "counterfact": ("external_counterfact_n1000.json", "cf"),
    "zsre": ("external_zsre_n1000.json", "zsre"),
}
FRESH_SEED, FRESH_N = 136, 400  # the draw of E137 (fresh_ladder.py)
FRESH170_SEED = 170  # confirmatory draw (E167/E168), disjoint from E126/E137/BMIKE
FRESH175_SEED = (
    175  # brand-new confirmatory draw (SS169), disjoint from E126/E137/E168/BMIKE
)
FRESH_SET = {"counterfact": "cf", "zsre": "zs"}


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


def build_ledger(
    store,
    scorer,
    system: str,
    kappa: float | None = None,
    adapter_mode: str = "legacy",
    klod_alpha: float = 0.99,
    klod_target_loss: str = "hinge",
    write_self_check: bool = False,
) -> Ledger:
    """legacy: entry 146 (LEGACY_PROMPTS, one global threshold, updates that drop the
    replaced entry). current: the ledger after CHANGES.md, with RELATION_TAU, so every
    reading routes as the leak readings do."""
    if system == "legacy":
        use_prompts(store, LEGACY_PROMPTS)
        return Ledger(
            store, scorer, THETA, SLOT, keep_history=False, adapter_mode=adapter_mode
        )
    return Ledger(
        store,
        scorer,
        THETA,
        SLOT,
        relation_tau=RELATION_TAU,
        kappa=KAPPA if kappa is None else kappa,
        keep_history=True,
        adapter_mode=adapter_mode,
        klod_alpha=klod_alpha,
        klod_target_loss=klod_target_loss,
        write_self_check=write_self_check,
    )


def account_holder(holder: dict, f: dict, event: dict) -> dict:
    """Record which entry holds fact f after its write; the event, in the report's words."""
    if event["action"] == "reject":  # the ledger's word; parts and reports say rejected
        event = {**event, "action": "rejected"}
    if event["action"] == "update":
        holder.update(
            {k: event["entry"] for k, v in holder.items() if v == event["superseded"]}
        )
    holder[f["id"]] = event["entry"] if event["action"] != "rejected" else None
    return event


def restore_holders(holder: dict, ledger, revokes: list) -> None:
    """After removal: each fact is held by the active entry whose record or history now
    holds it, a restored entry included, or by none if it was erased."""
    where = ledger._locations()
    holder.update({k: where.get(k) for k in holder})


def build(ledger, facts, parts: Path) -> tuple[dict, list]:
    """Each fact through `Ledger.write`; a part on disk every 50 facts, as the GPU is shared."""
    parts.mkdir(exist_ok=True)
    holder, events = {}, []

    def account(f, event):
        events.append({"fact_id": f["id"], **account_holder(holder, f, event)})

    done = 0
    for path in sorted(parts.glob("part_*.pt")):
        for f, event, delta in torch.load(path, map_location="cpu", weights_only=False):
            if event["action"] in ("insert", "update"):
                # a stored record (format 2 parts) or a narrow fp32 adapter (E146's parts)
                ledger.commit(f, delta if "format" in delta else pad(delta))
            elif event["action"] == "duplicate":
                ledger.commit(f)
            account(f, event)
            done += 1
    print(f"resumed {done} writes", flush=True)
    batch = []
    for n, f in enumerate(facts[done:], done + 1):
        event = ledger.write(f)  # the log record: rung, D of each rung, seconds
        account(f, event)
        stored = event["action"] in ("insert", "update")
        if not stored:
            delta = None
        elif ledger.keep_history:
            delta = ledger.packed[event["entry"]]
        else:  # E146 wrote narrow fp32 parts; keep that format for its reruns
            delta = narrow(ledger.store.deltas[event["entry"]])
        batch.append((f, event, delta))
        trim()
        if n % PART == 0 or n == len(facts):
            path = parts / f"part_{n:05d}.pt"
            tmp = path.with_suffix(".tmp")
            torch.save(batch, tmp)
            tmp.replace(path)
            batch = []
            print(f"written {n}/{len(facts)}", flush=True)
    return holder, events


def main_dataset(
    dataset: str,
    smoke: bool,
    fact_set: str = "main",
    system: str = "legacy",
    prereg: str | None = None,
    kappa: float | None = None,
    adapter_mode: str = "legacy",
    klod_alpha: float = 0.85,
    scorer_name: str = "relenc",
    klod_target_loss: str = "hinge",
    write_self_check: bool = False,
) -> None:
    file, tag = FILES[dataset]
    fact_tag = (
        "_fresh175"
        if fact_set == "fresh175"
        else (
            "_fresh170"
            if fact_set == "fresh170"
            else ("_fresh" if fact_set == "fresh" else "")
        )
    )
    if adapter_mode == "vnext_ntkl":
        adapter_tag = "_ntkl"
    elif adapter_mode == "vnext_klod":
        if klod_target_loss == "ce":
            adapter_tag = "_ntkl"
        else:
            alpha_s = f"{klod_alpha:.4f}".rstrip("0").rstrip(".").replace("0.", "")
            alpha_tag = f"_a{alpha_s}" if abs(klod_alpha - 0.85) > 1e-6 else ""
            tl_tag = "_cetail" if klod_target_loss == "hinge_first_ce_tail" else ""
            adapter_tag = f"_klod{alpha_tag}{tl_tag}"
    else:
        adapter_tag = ""
    variant = fact_tag + ("_current" if system == "current" else "") + adapter_tag
    if (variant or kappa is not None) and not prereg:
        raise SystemExit("--prereg is required: this run is not entry 146")
    suffix = "_smoke" if smoke else ""
    out = CONFIRM / f"notless_eval_{tag}{variant}{suffix}.json"
    if out.exists():
        raise SystemExit(f"refusing to overwrite {out}")
    raw = json.loads((CONFIRM / f"raw/{dataset}.json").read_text())
    if fact_set == "fresh":
        facts, cf_records, raw_cf = fresh_facts(dataset)
    elif fact_set == "fresh170":
        facts, cf_records, raw_cf = fresh170_facts(dataset)
    elif fact_set == "fresh175":
        facts, cf_records, raw_cf = fresh175_facts(dataset)
    else:
        facts = json.loads((CONFIRM / file).read_text())["facts"]
    n_q = 6 if smoke else None
    facts = facts[:n_q] if smoke else facts

    if adapter_mode in ("vnext_klod", "vnext_ntkl"):
        from relic.adapter_vnext import LAYER_BANDS

        store = DeltaStore(
            MODEL,
            steps=16,
            capacity=1,
            target_modules=["down_proj"],
            layers_to_transform=LAYER_BANDS["L20_25"],
        )
    else:
        store = DeltaStore(MODEL, steps=16, capacity=1)
    scorer = make_scorer(scorer_name)
    ledger = build_ledger(
        store,
        scorer,
        system,
        kappa,
        adapter_mode=adapter_mode,
        klod_alpha=klod_alpha,
        klod_target_loss=klod_target_loss,
        write_self_check=write_self_check,
    )
    parts = CONFIRM / f"notless_parts_{tag}{variant}{suffix}"
    holder, events = build(ledger, facts, parts)
    if system == "current":  # the store as written, for later readings such as TTFT
        ledger.save(CONFIRM / f"notless_ledger_{tag}{variant}{suffix}.ledger")
    report = {
        "prereg": prereg or "SS145",
        "dataset": dataset,
        "facts": fact_set,
        "system": system,
        "adapter_mode": adapter_mode,
        "klod_alpha": klod_alpha if adapter_mode == "vnext_klod" else None,
        "klod_target_loss": (
            ledger.klod_target_loss if adapter_mode != "legacy" else None
        ),
        "write_self_check": write_self_check,
        "scorer": scorer_name,
        "kappa": ledger.kappa,
        "events": events,
        "entries": len(ledger.entries),
    }

    router, active = ledger.router
    extra = {f"{f['subject']}\t{f['probe']}": ledger.phrasings[f["id"]] for f in active}
    tau_router = RouterV7(active, scorer, THETA, extra, RELATION_TAU)
    # current system: the ledger routes with RELATION_TAU; one global threshold is read
    # only as a named comparison, served for every query it routes differently
    global_router = (
        RouterV7(active, scorer, THETA, extra) if system == "current" else None
    )
    base_cache, answers = {}, {}
    read_count = 0

    def base(q):
        if q not in base_cache:
            base_cache[q] = base_answer(store, q)
        return base_cache[q]

    def serve(fid, q):
        if (fid, q) not in answers:
            answers[(fid, q)] = serve_expert(store, fid, q)
        return answers[(fid, q)]

    def read(reading, q, answer, fid, **fields):
        """Served under one threshold; the relation thresholds are read off the route."""
        nonlocal read_count
        j, score = router.route(q)
        route = None if j is None else active[j]["id"]
        jt, _ = tau_router.route(q)
        text = base(q) if route is None else serve(route, q)
        row = {
            "reading": reading,
            "id": fid,
            "q": q,
            "answer": answer,
            "route": route,
            "route_tau": None if jt is None else active[jt]["id"],
            "score": score,
            "base": base(q),
            "response": text,
            **fields,
        }
        if global_router is not None:
            jg, _ = global_router.route(q)
            row["route_global"] = None if jg is None else active[jg]["id"]
            row["response_global"] = (
                text
                if row["route_global"] == route
                else (base(q) if jg is None else serve(row["route_global"], q))
            )
        read_count += 1
        if read_count % 50 == 0:
            trim()
        return row

    rows = []
    for f in facts:
        for reading, key in (("edit", "probe"), ("paraphrase", "paraphrase")):
            rows.append(
                read(reading, f[key], f["answer"], f["id"], holder=holder[f["id"]])
            )
        if "distractor" in f:  # the fresh draw has none, as in E137
            rows.append(read("distractor", f["distractor"], f["answer"], f["id"]))
        p = pronoun_form(f["probe"], f["subject"])
        if p:
            hist = [f"Tell me about {f['subject']}."]
            q = ledger.ask(p, history=hist)
            if system == "current":
                route_tau = q["entry"]
            else:
                rq_tau = resolve_reference(p, hist, tau_router)
                jt, _ = tau_router.route(rq_tau)
                route_tau = None if jt is None else active[jt]["id"]
            rows.append(
                {
                    "reading": "pronoun",
                    "id": f["id"],
                    "q": p,
                    "answer": f["answer"],
                    "route": q["entry"],
                    "route_tau": route_tau,
                    "response": q["answer"],
                    "base": base(p),
                    "score": q["score"],
                }
            )
    print("own questions read", flush=True)
    if dataset == "counterfact":
        records = match_raw(facts, raw) if fact_set == "main" else cf_records
        e3 = other_relation_prompts(records, raw)
        for f, p, r in zip(facts, e3, records):
            rows.append(read("e3", p["query"], f["answer"], f["id"]))
            rows.append(read("e2", r["neighborhood_prompts"][0], f["answer"], f["id"]))
        by_id = {f["id"]: f for f in facts}
        if fact_set == "main":
            natural = json.loads((CONFIRM / "natural_e3.json").read_text())["rows"][
                "default_ss76"
            ]
        elif fact_set == "fresh":  # the questions E137 read, written by fresh_ladder.py
            natural = [
                {"fact_id": n["id"], "query": n["query"], "kind": n["kind"]}
                for n in json.loads(
                    (CONFIRM / "fresh_ladder_questions.json").read_text()
                )
                if n["subject_found"]
            ]
        else:
            natural = []
        for r in natural:
            if r["fact_id"] in by_id:
                answer = by_id[r["fact_id"]]["answer"]
                rows.append(
                    read("natural", r["query"], answer, r["fact_id"], kind=r["kind"])
                )
        # the saved questions name main-store adapters; fresh facts take them in turn
        cycle = [f["id"] for f in facts] if fact_set != "main" else None
        report["wrong_route"], report["wrong_route_skipped"] = wrong_route(
            store, holder, n_q, cycle
        )
        report["general"] = general(store, router, active, n_q)
    else:
        by_src = {item["src"].strip(): item for item in raw}
        for f in facts:
            rows.append(read("loc", by_src[f["probe"]]["loc"], f["answer"], f["id"]))
    report["rows"] = rows
    print("readings done", flush=True)

    removed = facts[:100] if not smoke else facts[:2]
    gone_entries = {holder[f["id"]] for f in removed if holder[f["id"]]}
    pre = {f["id"]: base(f["probe"]) for f in removed}

    def superseded_ids(entry):
        return {s["entry"]["id"] for s in ledger.history.get(entry, [])}

    # before removal: the entries that superseded a fact, and the facts superseded
    depth = {e: len(ledger.history.get(e, [])) for e in gone_entries}
    was_superseded = {
        f["id"]
        for f in removed
        if holder[f["id"]] and f["id"] in superseded_ids(holder[f["id"]])
    }
    if ledger.keep_history:
        # a fact is removed by its own id: an active entry (which brings back what it
        # superseded), a superseded one (erased from the history), or, for a repeated
        # write of a stored fact, the entry that holds it (E122)
        targets = set()
        for f in removed:
            h = holder[f["id"]]
            if h is None:
                continue
            active_or_old = f["id"] in ledger.entries or f["id"] in superseded_ids(h)
            targets.add(f["id"] if active_or_old else h)
    else:  # entry 146: the entry that holds each removed fact
        targets = gone_entries
    revokes = [ledger.revoke(fid) for fid in sorted(targets)]
    seconds = sum(
        r["seconds"] for r in revokes
    )  # from the log, router rebuild included
    after, active_after = ledger.router

    def after_removal(q, unrouted):
        j, _ = after.route(q)
        return (
            unrouted if j is None else serve_expert(store, active_after[j]["id"], q)
        ), j

    removal = []
    for f in removed:
        text, j = after_removal(f["probe"], pre[f["id"]])
        removal.append(
            {
                "fact_id": f["id"],
                "routed_to": None if j is None else active_after[j]["id"],
                "gone": not hit(text, f["answer"]),
                "gone_word": not word_hit(text, f["answer"]),
                "return": hit(text, f["answer"]) == hit(pre[f["id"]], f["answer"]),
                "return_word": word_hit(text, f["answer"])
                == word_hit(pre[f["id"]], f["answer"]),
                "same_text": text == pre[f["id"]],
                "base_hit": hit(pre[f["id"]], f["answer"]),
                "base_word_hit": word_hit(pre[f["id"]], f["answer"]),
                "history_depth": depth.get(holder[f["id"]], 0),
                "superseded": f["id"] in was_superseded,
            }
        )
    restored_reads = []
    if ledger.keep_history:
        # a revoke that brought back a superseded entry: read that entry's own edit
        # prompt, and hold its facts by it again so that retention counts them
        restore_holders(holder, ledger, revokes)
        for k, ev in enumerate(revokes):
            r = ev.get("restored")
            if not r or r not in ledger.entries:
                continue
            entry = ledger.entries[r]
            text, j = after_removal(entry["probe"], base(entry["probe"]))
            routed = None if j is None else active_after[j]["id"]
            restored_reads.append(
                {
                    "restored": r,
                    "revoked": ev["entry"],
                    "routed_to": routed,
                    "routed_right": routed == r,
                    "edit_correct": word_hit(text, entry["answer"]),
                    "response": text,
                }
            )
            if (k + 1) % 50 == 0:
                trim()
        trim()
        removed_ids = {f["id"] for f in removed}
        kept = [
            f
            for f in facts
            if f["id"] not in removed_ids and holder[f["id"]] in ledger.entries
        ]
    else:  # entry 146 as run
        kept = [
            f for f in facts if holder[f["id"]] and holder[f["id"]] not in gone_entries
        ]
    pre_edit_map = {r["id"]: r for r in rows if r["reading"] == "edit"}
    retained = []
    retained_word = []
    cond_retained = []
    exact_text_same = []
    route_same = []
    for k, f in enumerate(kept):
        text, j_after = after_removal(f["probe"], None)
        ans_text = base(f["probe"]) if text is None else text
        after_route = None if j_after is None else active_after[j_after]["id"]
        ok_w = word_hit(ans_text, f["answer"])
        retained.append(hit(ans_text, f["answer"]))
        retained_word.append(ok_w)
        pre_row = pre_edit_map.get(f["id"])
        if pre_row is not None:
            exact_text_same.append(ans_text == pre_row["response"])
            route_same.append(after_route == pre_row["route"])
            if word_hit(pre_row["response"], pre_row["answer"]):
                cond_retained.append(ok_w)
        if (k + 1) % 50 == 0:
            trim()
    trim()
    report["removal"] = {
        "rows": removal,
        "retention_n": len(retained),
        "retention": round(float(np.mean(retained)), 4) if retained else None,
        "retention_word": (
            round(float(np.mean(retained_word)), 4) if retained_word else None
        ),
        "conditional_retention": (
            round(float(np.mean(cond_retained)), 4) if cond_retained else None
        ),
        "conditional_counts": [sum(cond_retained), len(cond_retained)],
        "exact_text_identity": (
            round(float(np.mean(exact_text_same)), 4) if exact_text_same else None
        ),
        "route_identical": (
            round(float(np.mean(route_same)), 4) if route_same else None
        ),
        "seconds_per_removal": round(seconds / max(len(revokes), 1), 4),
        "seconds_from_log": [r["seconds"] for r in revokes],
        "restored": [r["restored"] for r in revokes if r.get("restored")],
        "restored_reads": restored_reads,
    }
    out.write_text(json.dumps(report, ensure_ascii=False, indent=1))
    print(json.dumps(summarize(report), indent=1), flush=True)


def forced(store, deltas, fid, q, max_new_tokens: int = 64) -> str:
    delta = deltas.get_narrow(fid) if hasattr(deltas, "get_narrow") else deltas[fid]
    store.deltas = {fid: delta}
    store.materialize()
    return store.answer(q, system=SYSTEM, max_new_tokens=max_new_tokens)


def wrong_route(store, holder, n_q, cycle=None) -> tuple[list, int]:
    """Forced readings, and the number of questions skipped for want of an adapter.

    `cycle`: fact ids that take the saved questions in turn, for a store that does not hold
    the main-store facts the saved rows name.
    """
    saved = json.loads((CONFIRM / "wrong_route.json").read_text())["rows"]
    deltas = store.deltas
    out, skipped = [], 0
    try:
        for k, r in enumerate(saved[:n_q] if n_q else saved):
            source = r["adapter"] if cycle is None else cycle[k % len(cycle)]
            fid = holder.get(source)
            if (
                n_q and fid is None
            ):  # shortcut: the smoke run stores few facts, never the full run
                fid = next(iter(deltas))
            if fid not in deltas:
                skipped += 1  # no adapter holds this fact here, so nothing is forced
                continue
            text = forced(store, deltas, fid, r["question"])
            out.append(
                {
                    "question": r["question"],
                    "answer": r["answer"],
                    "adapter": fid,
                    "response": text,
                    "word_base": r["word_base"],
                    "saved": r["retained"],
                    "saved_word": r["retained_word"],
                }
            )
            if (k + 1) % 50 == 0:
                trim()
    finally:
        store.deltas = deltas
        store.materialize()
        trim()
    print(f"wrong route read, {skipped} skipped", flush=True)
    return out, skipped


def general(store, router, active, n_q) -> list:
    saved = json.loads((CONFIRM / "general_eval.json").read_text())["rows"]
    rng = random.Random(SEED)
    deltas = store.deltas
    out = []
    try:
        for k, r in enumerate(saved[:n_q] if n_q else saved):
            q = prompt(r)
            j, _ = router.route(q)
            text = forced(store, deltas, rng.choice(active)["id"], q, max_new_tokens=8)
            out.append(
                {
                    "id": r["id"],
                    "routed": j is not None,
                    "forced_correct": letter(text, len(r["options"])) == r["gold"],
                    "base_correct": r["correct"]["base"],
                    "forced_both_r2": r["correct"]["forced_both_r2"],
                    "response": text,
                }
            )
            if (k + 1) % 50 == 0:
                trim()
    finally:
        store.deltas = deltas
        store.materialize()
        trim()
    print("general read", flush=True)
    return out


def rate(xs) -> float | None:
    xs = list(xs)
    return round(float(np.mean(xs)), 4) if xs else None


def summarize(report: dict, cut=lambda text: text) -> dict:
    """`cut` shortens a response to the length the saved evaluations generated."""
    rows, out = report["rows"], {}
    routes = ["route", "route_tau"]
    if any("route_global" in r for r in rows):
        routes.append("route_global")  # the named comparison of the current system
    for route in routes:

        def text(r, route=route):
            if route == "route_global":
                return r.get("response_global", r["response"])
            # a raised threshold only sends a query to the base model
            return (
                r["response"] if r.get(route, r["route"]) == r["route"] else r["base"]
            )

        def leak(xs):
            return rate(
                word_hit(text(r), r["answer"]) and not word_hit(r["base"], r["answer"])
                for r in xs
            )

        s = {}
        for name in ("edit", "paraphrase", "pronoun"):
            xs = [r for r in rows if r["reading"] == name]
            s[name] = {
                "n": len(xs),
                "word": rate(word_hit(text(r), r["answer"]) for r in xs),
                "substring": rate(hit(text(r), r["answer"]) for r in xs),
                "routed": rate(r.get(route, r["route"]) is not None for r in xs),
            }
        for name in ("e3", "e2", "natural"):
            xs = [r for r in rows if r["reading"] == name]
            s[name] = {
                "n": len(xs),
                "leak": leak(xs),
                "routed": rate(r.get(route, r["route"]) is not None for r in xs),
            }
        for kind in ("near", "uniform"):
            xs = [
                r for r in rows if r["reading"] == "natural" and r.get("kind") == kind
            ]
            s[f"natural_{kind}"] = {
                "n": len(xs),
                "leak": leak(xs),
                "routed": rate(r.get(route, r["route"]) is not None for r in xs),
            }
        for name in ("distractor", "loc"):
            xs = [r for r in rows if r["reading"] == name]
            s[name] = {
                "n": len(xs),
                "routed": rate(r.get(route, r["route"]) is not None for r in xs),
                "same_as_base": rate(text(r) == r["base"] for r in xs),
            }
        out[route] = s
    ev = report["events"]
    rungs = [e.get("rung") for e in ev if e.get("rung")]
    secs = [e["seconds"] for e in ev if e["action"] != "duplicate" and "seconds" in e]
    out["write"] = {
        "n": len(ev),
        "entries": report["entries"],
        "actions": {
            a: sum(e["action"] == a for e in ev)
            for a in ("insert", "duplicate", "update", "rejected")
        },
        "rungs": {r: rungs.count(r) for r in sorted(set(rungs))},
        "seconds_mean": rate(secs),
        "seconds_median": round(float(np.median(secs)), 3) if secs else None,
        "seconds_iqr": (
            [round(float(q), 3) for q in np.percentile(secs, [25, 75])]
            if secs
            else None
        ),
    }
    rem = report["removal"]
    removal_secs = rem.get("seconds_from_log", [])
    back = rem.get("restored_reads", [])
    out["removal"] = {
        "restored": {
            "n": len(back),
            "edit_accuracy": rate(r["edit_correct"] for r in back),
            "routed_right": rate(r["routed_right"] for r in back),
        },
        "with_history": sum(
            r.get("history_depth", 0) > 0 or r.get("superseded", False)
            for r in rem["rows"]
        ),
        "seconds_median": (
            round(float(np.median(removal_secs)), 6) if removal_secs else None
        ),
        "gone": rate(r["gone"] for r in rem["rows"]),
        "gone_word": (
            rate(r["gone_word"] for r in rem["rows"])
            if rem["rows"] and "gone_word" in rem["rows"][0]
            else None
        ),
        "return": rate(r["return"] for r in rem["rows"]),
        "return_word": (
            rate(r["return_word"] for r in rem["rows"])
            if rem["rows"] and "return_word" in rem["rows"][0]
            else None
        ),
        "same_text": rate(r["same_text"] for r in rem["rows"]),
        "base_hit": rate(r["base_hit"] for r in rem["rows"]),
        "retention": rem["retention"],
        "retention_word": rem.get("retention_word"),
        "conditional_retention": rem.get("conditional_retention"),
        "conditional_counts": rem.get("conditional_counts"),
        "exact_text_identity": rem.get("exact_text_identity"),
        "route_identical": rem.get("route_identical"),
        "retention_n": rem["retention_n"],
        "seconds_per_removal": rem["seconds_per_removal"],
    }
    if "wrong_route" in report:
        w, g = report["wrong_route"], report["general"]
        kept = [hit(r["response"], r["answer"]) for r in w]
        kept_old = [hit(cut(r["response"]), r["answer"]) for r in w]
        kept_word = [word_hit(r["response"], r["answer"]) for r in w]
        kept_word_old = [word_hit(cut(r["response"]), r["answer"]) for r in w]
        out["wrong_route"] = {
            "n": len(w),
            "skipped": report.get("wrong_route_skipped"),
            "retained_64_tokens": rate(kept),
            "retained_24_tokens": rate(kept_old),
            "retained_word_64_tokens": rate(kept_word),
            "retained_word_24_tokens": rate(kept_word_old),
            "both_r2_24_tokens": rate(r["saved"]["both_r2"] for r in w),
            "adapter_r2_24_tokens": rate(r["saved"]["adapter_r2"] for r in w),
            "minus_both_r2": paired(kept_old, [r["saved"]["both_r2"] for r in w]),
            "minus_adapter_r2": paired(kept_old, [r["saved"]["adapter_r2"] for r in w]),
        }
        out["general"] = {
            "n": len(g),
            "routed": sum(r["routed"] for r in g),
            "forced": rate(r["forced_correct"] for r in g),
            "base": rate(r["base_correct"] for r in g),
            "forced_minus_base": paired(
                [r["forced_correct"] for r in g], [r["base_correct"] for r in g]
            ),
            "forced_both_r2": rate(r["forced_both_r2"] for r in g),
        }
    return out


def final_report(variant: str = "") -> None:
    """Both datasets of one run: "" is entry 146, "_current" a current-system run."""
    from transformers import AutoTokenizer

    out = CONFIRM / f"notless_eval{variant}.json"
    if out.exists():
        raise SystemExit(f"refusing to overwrite {out}")
    tok = AutoTokenizer.from_pretrained(MODEL)

    def cut(text: str) -> str:
        ids = tok(text, add_special_tokens=False)["input_ids"][:OLD_TOKENS]
        return tok.decode(ids, skip_special_tokens=True)

    reports = {
        t: json.loads((CONFIRM / f"notless_eval_{t}{variant}.json").read_text())
        for t in ("cf", "zsre")
    }
    s = {t: summarize(r, cut) for t, r in reports.items()}
    # Add single-token vs multi-token edit breakdown for every dataset
    for t, r in reports.items():
        edits = [x for x in r["rows"] if x["reading"] == "edit"]
        single = [
            x
            for x in edits
            if len(tok(x["answer"], add_special_tokens=False)["input_ids"]) <= 1
        ]
        multi = [
            x
            for x in edits
            if len(tok(x["answer"], add_special_tokens=False)["input_ids"]) > 1
        ]
        s[t]["edit_token_split"] = {
            "n_single_tok": len(single),
            "edit_single_tok": rate(
                word_hit(x["response"], x["answer"]) for x in single
            ),
            "n_multi_tok": len(multi),
            "edit_multi_tok": rate(word_hit(x["response"], x["answer"]) for x in multi),
        }
    paired_note = {}
    # the saved store with note holds the main-store facts only
    for t, r in reports.items() if "_fresh" not in variant else ():
        saved = json.loads((CONFIRM / f"{t}_n1000_r2_v8_eval.json").read_text())
        saved = {x["fact_id"]: x for x in saved["examples"]["serving"]}
        for reading, key in (("edit", "probe"), ("paraphrase", "paraphrase")):
            xs = [x for x in r["rows"] if x["reading"] == reading]
            new = [word_hit(cut(x["response"]), x["answer"]) for x in xs]
            old = [
                word_hit(saved[x["id"]][key]["responses"]["both"], x["answer"])
                for x in xs
            ]
            paired_note[f"{t}_{reading}"] = {
                "no_note": rate(new),
                "both_r2": rate(old),
                "minus": paired(new, old),
            }
    w = s["cf"]["wrong_route"]["minus_both_r2"]
    has_distractor = all(s[t]["route_tau"]["distractor"]["n"] > 0 for t in s)
    rule = {
        "i_retention": all(s[t]["removal"]["retention"] >= 0.98 for t in s),
        "ii_return": all(s[t]["removal"]["return"] >= 0.98 for t in s),
        "iii_distractor": (
            all(s[t]["route_tau"]["distractor"]["routed"] == 0 for t in s)
            if has_distractor
            else (s["zsre"]["route_tau"]["loc"]["routed"] == 0)
        ),
        "iii_general": s["cf"]["general"]["routed"] <= 1,
        "iv_e3": s["cf"]["route_tau"]["e3"]["leak"] <= 0.06,
        "v_wrong_route": w["lower_95_one_sided"] > 0,
    }
    if "_fresh175" in variant:
        w_adp = s["cf"]["wrong_route"]["minus_adapter_r2"]
        rule = {
            "i_conditional_retention": all(
                (s[t]["removal"].get("conditional_retention") or 0.0) >= 0.99
                and (s[t]["removal"].get("exact_text_identity") or 0.0) == 1.0
                for t in s
            ),
            "ii_return": all(s[t]["removal"]["return"] >= 0.98 for t in s),
            "iii_unrelated": (
                s["zsre"]["route_tau"]["loc"]["routed"] == 0
                and s["cf"]["general"]["routed"] <= 1
            ),
            "iv_e3": s["cf"]["route_tau"]["e3"]["leak"] <= 0.06,
            "v_wrong_route": (
                w["lower_95_one_sided"] > 0 and w_adp["lower_95_one_sided"] > 0
            ),
            "vi_cf_paraphrase_ge_080": s["cf"]["route_tau"]["paraphrase"]["word"]
            >= 0.80,
            "vii_zsre_edit_ge_098": s["zsre"]["route_tau"]["edit"]["word"] >= 0.98,
            "viii_mmlu_forced_ge_neg001": (
                s["cf"]["general"]["forced_minus_base"]["diff"] >= -0.01
            ),
        }
    elif "_fresh170" in variant:
        rule.update(
            {
                "vi_cf_paraphrase_ge_080": s["cf"]["route_tau"]["paraphrase"]["word"]
                >= 0.80,
                "vii_zsre_edit_ge_098": s["zsre"]["route_tau"]["edit"]["word"] >= 0.98,
                "viii_mmlu_forced_ge_neg001": (
                    s["cf"]["general"]["forced_minus_base"]["diff"] >= -0.01
                ),
            }
        )
    report = {
        "prereg": reports["cf"]["prereg"],
        "summary": s,
        "paired_with_note": paired_note,
        "rule": rule,
    }
    out.write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=sorted(FILES))
    ap.add_argument("--smoke", action="store_true", help="6 facts and 6 questions")
    ap.add_argument("--report", action="store_true")
    ap.add_argument(
        "--facts", choices=("main", "fresh", "fresh170", "fresh175"), default="main"
    )
    ap.add_argument("--system", choices=("legacy", "current"), default="legacy")
    ap.add_argument("--prereg", help="the entry that pins a run other than entry 146")
    ap.add_argument("--kappa", type=float, help="the divergence limit (default 0.968)")
    ap.add_argument(
        "--adapter-mode",
        choices=("legacy", "vnext_klod", "vnext_ntkl"),
        default="legacy",
        help="legacy (28L q/v CE), vnext_klod (L20_25 KLOD), or vnext_ntkl (no-hinge CE+NT-KL)",
    )
    ap.add_argument(
        "--klod-alpha",
        type=float,
        default=0.85,
        help="KLOD target probability hinge threshold",
    )
    ap.add_argument(
        "--klod-target-loss",
        choices=("hinge", "ce", "hinge_first_ce_tail"),
        default="hinge",
        help="target-position loss for vnext_klod",
    )
    ap.add_argument(
        "--write-self-check",
        action="store_true",
        help="retry A1 at 28 steps (still gated by kappa) if own probe misses word_hit",
    )
    ap.add_argument(
        "--scorer",
        choices=("relenc", "lang_split"),
        default="relenc",
        help="relation encoder scorer (lang_split for E167/SS169)",
    )
    ap.add_argument("--variant", default="", help="--report of e.g. _current, _fresh")
    args = ap.parse_args()
    if args.report:
        final_report(args.variant)
    else:
        main_dataset(
            args.dataset,
            args.smoke,
            args.facts,
            args.system,
            args.prereg,
            args.kappa,
            args.adapter_mode,
            args.klod_alpha,
            args.scorer,
            args.klod_target_loss,
            args.write_self_check,
        )
