"""Pillar A (Hybrid Zero-Overfitting Router) full E164 benchmark evaluation.

Evaluates ``HybridTwoStageRouter`` (frozen ``relenc`` + frozen
``BAAI/bge-reranker-v2-m3`` over ``SubjectIndex(morphology=True)``, zero
fine-tuning) against ``relenc`` and ``lang_split`` on the E164 suite:
CounterFact N=1000, zsRE N=1000, MMLU/ARC 1000, BMIKE-53 columns A and B,
E142 labelled near-neighbors, E137 fresh natural questions, the hub slice,
and latency.

Dev calibration (never test, never BMIKE) is documented on
``_calibrate_hybrid_on_dev``. Heavy model imports stay at module top, as they
were; the calibration helpers themselves do not load weights.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import re
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "text"))

from router_v7_select import threshold_fpr  # noqa: E402
from router_vnext_eval import (  # noqa: E402
    BOOT,
    CONFIRM,
    SEED,
    THETA,
    _bmike_e3_for_col_b,
    _build_router,
    _eval_dataset_kinds,
    _id_to_idx_map,
    _read_bmike_rows,
    _release_memory,
    _route_index,
    _score_e142_arm,
    benchmark_latency,
    build_bi_scorer,
    build_hub_slice,
    build_verifier,
    eval_hub_slice,
    evaluate_promotion_rule,
    load_eval_bundle,
    paired_bootstrap,
    rate,
    summarize_bmike_column,
    summarize_e142,
)
from xling_route import e3 as bmike_e3  # noqa: E402

from relic.router import (  # noqa: E402
    RELATION_TAU,
    HybridTwoStageRouter,
    SubjectIndex,
    clause_with_span,
    find_subject,
    is_question_query,
)

W_Q_GRID = (0.0, 0.25, 0.5, 0.75, 1.0)
TAU_TR_CAP = 0.85
_EVAL_ARMS = ("relenc", "lang_split", "vnext_bge")
# The SS158 map keeps a translation only when it contains one placeholder X.
_PLACEHOLDER_RE = re.compile(r"(?<![^\W_])X(?![^\W_])")


def _build_hybrid(
    facts: list[dict],
    *,
    en_scorer,
    verifier,
    tau: float,
    tau_q: float,
    tau_tr: float,
    w_cloze: float = 0.85,
    w_q: float = 0.50,
    shortlist_scorer=None,
):
    idx = SubjectIndex(morphology=True)
    for i, f in enumerate(facts):
        fid = str(f.get("id", f"f{i:04d}"))
        idx.add(fid, {**f, "id": fid}, rewrites=f.get("rewrites", ()))
    return HybridTwoStageRouter(
        idx,
        en_scorer,
        verifier,
        tau=tau,
        tau_q=tau_q,
        tau_tr=tau_tr,
        w_cloze=w_cloze,
        w_q=w_q,
        relation_tau=RELATION_TAU,
        shortlist_scorer=shortlist_scorer,
        shortlist_k=8,
        use_rewrites=False,
    )


def _dev_fid(fact: dict, index: int) -> str:
    return str(fact.get("id", f"f{index:04d}"))


def _relation_label(fact: dict) -> str | None:
    """Relation id when the fact has one that is not the zsRE placeholder."""
    rid = fact.get("relation_id")
    if rid:
        return str(rid)
    rel = fact.get("relation")
    if rel and str(rel) not in {"external", "None"}:
        return str(rel)
    return None


def _question_paraphrases(fact: dict) -> list[str]:
    """Question-form paraphrases stored on a dev fact, in list order."""
    raw = fact.get("paraphrases") or []
    if isinstance(raw, str):
        raw = [raw]
    texts: list[str] = []
    for text in raw:
        if text and text not in texts:
            texts.append(text)
    single = fact.get("paraphrase")
    if single and single not in texts:
        texts.append(single)
    return [text for text in texts if is_question_query(text)]


def substitute_subject(text: str, old: str, new: str) -> str | None:
    """Replace one subject span. None when the subject cannot be located."""
    if not text or not old or not new:
        return None
    span = find_subject(text, old)
    if span is None:
        return None
    start, end = span
    replaced = text[:start] + new + text[end:]
    if find_subject(replaced, new) is None:
        return None
    return replaced


def build_question_form_negatives(dev: list[dict], seed: int = SEED) -> list[dict]:
    """One question-form negative per dev fact, built only from dev.

    Use the fact's own ``negative`` when ``is_question_query`` is already
    true. Otherwise copy a question paraphrase from another dev zsRE fact
    (``relation_id is None``) with a different subject. When both facts carry
    a relation label, require a different relation and prefer those donors
    over donors whose relation is unknown. Substitute this fact's subject
    for the donor subject. Skip the fact when no donor substitutes. The draw
    is ``random.Random(seed)`` in dev order, and an own question negative
    does not consume the generator.
    """
    rng = random.Random(seed)
    donors = []
    for j, fact in enumerate(dev):
        if fact.get("relation_id") is not None:
            continue
        questions = _question_paraphrases(fact)
        if questions:
            donors.append((j, fact, questions))

    built: list[dict] = []
    for i, fact in enumerate(dev):
        own = fact.get("negative") or ""
        if own and is_question_query(own):
            built.append(
                {
                    "text": own,
                    "source": "own",
                    "donor_index": None,
                    "fact_index": i,
                }
            )
            continue
        label = _relation_label(fact)
        strict: list[dict] = []
        loose: list[dict] = []
        for j, donor, questions in donors:
            if j == i or donor.get("subject") == fact.get("subject"):
                continue
            donor_label = _relation_label(donor)
            both = label is not None and donor_label is not None
            if both and donor_label == label:
                continue
            swapped = None
            for question in questions:
                candidate = substitute_subject(
                    question, donor["subject"], fact["subject"]
                )
                if candidate is not None and is_question_query(candidate):
                    swapped = candidate
                    break
            if swapped is None:
                continue
            slot = {"donor_index": j, "text": swapped}
            if both and donor_label != label:
                strict.append(slot)
            else:
                loose.append(slot)
        pool = strict if strict else loose
        if not pool:
            built.append(
                {
                    "text": None,
                    "source": "skipped",
                    "donor_index": None,
                    "fact_index": i,
                }
            )
            continue
        pool.sort(key=lambda slot: slot["donor_index"])
        picked = rng.choice(pool)
        built.append(
            {
                "text": picked["text"],
                "source": "constructed",
                "donor_index": picked["donor_index"],
                "fact_index": i,
            }
        )
    return built


def question_negative_counts(built: list[dict]) -> dict:
    """Counts recorded next to ``tau_q`` (own, constructed, skipped)."""
    n_own = sum(item["source"] == "own" for item in built)
    n_constructed = sum(item["source"] == "constructed" for item in built)
    n_skipped = sum(item["source"] == "skipped" for item in built)
    return {
        "n_dev": len(built),
        "n_negatives": n_own + n_constructed,
        "n_originally_question_form": n_own,
        "n_constructed": n_constructed,
        "n_skipped": n_skipped,
    }


def apply_turkish_map(text: str, subject: str, mapping: dict[str, str]) -> str | None:
    """Replace ``subject`` with ``X``, look up ``mapping``, put ``subject`` back.

    Dev negatives are English templates with the subject filled in. The SS158
    map is keyed by that template with the subject written as ``X`` (for
    example ``Lutry's headquarters are in`` -> ``X's headquarters are in``).
    The Turkish value is kept only when it still has one placeholder, which
    is then replaced by the original subject. Missing keys return None.
    """
    if not text or not subject or subject not in text:
        return None
    key = text.replace(subject, "X")
    turkish = mapping.get(key)
    if turkish is None:
        turkish = mapping.get(key.strip())
    if not turkish:
        return None
    matches = list(_PLACEHOLDER_RE.finditer(turkish))
    if len(matches) != 1:
        return None
    match = matches[0]
    return turkish[: match.start()] + subject + turkish[match.end() :]


def load_relenc_tr_map(path: Path | None = None) -> dict[str, str]:
    """Load the SS158 English-relation -> Turkish map. No model, no network."""
    src = Path(path) if path is not None else CONFIRM / "relenc_tr_map.json"
    payload = json.loads(Path(src).read_text(encoding="utf-8"))
    raw = payload.get("map", payload) if isinstance(payload, dict) else {}
    return {str(key): str(value) for key, value in raw.items()}


def translate_aligned(items: list[tuple[str, str]], mapping: dict[str, str]) -> dict:
    """Translate ``(text, subject)`` pairs. Untranslated entries are None."""
    texts: list[str | None] = []
    n = 0
    n_hit = 0
    for text, subject in items:
        if not text:
            texts.append(None)
            continue
        n += 1
        turkish = apply_turkish_map(text, subject, mapping)
        texts.append(turkish)
        if turkish is not None:
            n_hit += 1
    return {
        "texts": texts,
        "n": n,
        "n_translated": n_hit,
        "coverage": round(n_hit / n, 6) if n else 0.0,
    }


def auroc_numpy(pos, neg) -> float:
    """Mann-Whitney AUROC. ``pos`` is the positive class (label 1).

    Ties score 0.5. Empty input returns NaN. Pure NumPy, no sklearn.
    """
    positive = np.asarray(list(pos), dtype=float)
    negative = np.asarray(list(neg), dtype=float)
    positive = positive[np.isfinite(positive)]
    negative = negative[np.isfinite(negative)]
    if positive.size == 0 or negative.size == 0:
        return float("nan")
    greater = np.mean(positive[:, None] > negative[None, :])
    ties = np.mean(positive[:, None] == negative[None, :])
    return float(greater + 0.5 * ties)


def score_distribution(scores) -> dict:
    """n, mean, median, p05, p95. Empty scores leave the stats as None."""
    arr = np.asarray(list(scores), dtype=float)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return {"n": 0, "mean": None, "median": None, "p05": None, "p95": None}
    return {
        "n": int(arr.size),
        "mean": round(float(arr.mean()), 6),
        "median": round(float(np.median(arr)), 6),
        "p05": round(float(np.percentile(arr, 5)), 6),
        "p95": round(float(np.percentile(arr, 95)), 6),
    }


def summarize_overlap(pos: dict, neg: dict) -> dict:
    """Per-scorer positive/negative summary and near-vs-positive AUROC."""
    out = {}
    for name in ("relenc", "bge", "fused"):
        positive = list(pos.get(name, []))
        negative = list(neg.get(name, []))
        auc = auroc_numpy(positive, negative)
        out[name] = {
            "positive": score_distribution(positive),
            "negative": score_distribution(negative),
            "auroc": round(auc, 6) if math.isfinite(auc) else None,
        }
    return out


def clamp_tau_tr(scores, limit: float = 0.05, cap: float = TAU_TR_CAP) -> dict:
    """``min(threshold_fpr(scores, 0.05), 0.85)``. Empty scores use the cap."""
    values = [float(s) for s in scores]
    n = len(values)
    if n == 0:
        return {
            "tau_tr": float(cap),
            "tau_tr_raw": None,
            "clamp_applied": True,
            "n": 0,
        }
    raw = float(threshold_fpr(values, limit))
    applied = (not math.isfinite(raw)) or raw > cap
    tau = float(cap) if applied else raw
    return {
        "tau_tr": tau,
        "tau_tr_raw": raw,
        "clamp_applied": bool(applied),
        "n": n,
    }


def _fuse(relenc: float, verifier: float, weight: float) -> float:
    return float(weight) * float(relenc) + (1.0 - float(weight)) * float(verifier)


def question_grid_rows(
    pos_pairs: list[tuple[float, float] | None],
    neg_pairs: list[list[tuple[float, float]]],
    grid: tuple[float, ...] = W_Q_GRID,
    limit: float = 0.05,
) -> list[dict]:
    """Dev question operating point at each fusion weight.

    ``pos_pairs`` are own-fact ``(relenc, verifier)`` scores (None -> 0).
    ``neg_pairs`` are per-negative lists of candidate pairs (empty -> 0).
    The fused score is ``w * relenc + (1 - w) * verifier``, which is the
    en_q path and does not depend on language detection. ``tau_q(w)`` is
    ``threshold_fpr`` of the negative fused scores. Recall is the fraction
    of positives whose own fused score is at least that threshold.
    """
    rows = []
    for weight in grid:
        w = float(weight)
        pos_scores = [
            0.0 if pair is None else _fuse(pair[0], pair[1], w) for pair in pos_pairs
        ]
        neg_scores = []
        for cands in neg_pairs:
            if not cands:
                neg_scores.append(0.0)
            else:
                neg_scores.append(max(_fuse(r, v, w) for r, v in cands))
        if neg_scores:
            tau = float(threshold_fpr(neg_scores, limit))
            fpr = float(np.mean(np.asarray(neg_scores, dtype=float) >= tau))
        else:
            tau = 1.0
            fpr = 0.0
        if pos_scores:
            recall = float(np.mean(np.asarray(pos_scores, dtype=float) >= tau))
        else:
            recall = 0.0
        rows.append(
            {
                "w": w,
                "tau_q": tau,
                "recall": recall,
                "fpr": fpr,
                "n_pos": len(pos_scores),
                "n_neg": len(neg_scores),
            }
        )
    return rows


def select_w_q_row(rows: list[dict]) -> dict:
    """Maximise dev question recall.

    Tie-break: lower dev negative FPR, then ``w`` closest to 0.5, then
    the smaller ``w``.
    """
    if not rows:
        raise ValueError("w_q grid is empty")

    def _key(row: dict) -> tuple:
        w = float(row["w"])
        return (float(row["recall"]), -float(row["fpr"]), -abs(w - 0.5), -w)

    return max(rows, key=_key)


def candidate_component_scores(router, query: str) -> list[tuple[str, float, float]]:
    """``(fact id, relenc, verifier)`` for each shortlisted candidate.

    Same candidate set and the same two components as
    ``HybridTwoStageRouter.score``, without the language-mode switch.
    An empty list means Stage-1 returned nobody; callers score that as 0.
    """
    fids, spans = router.candidates(query)
    if not fids:
        return []
    fids, spans = router._shortlist(query, fids, spans)
    clause_cache: dict[tuple[int, int], str] = {}
    items: list[dict] = []
    for fid, span in zip(fids, spans):
        clause = clause_cache.get(span)
        if clause is None:
            clause = clause_with_span(query, span)[0]
            clause_cache[span] = clause
        items.append(router._verifier_item(clause, fid))
    verifier_scores = [float(s) for s in router.verifier.score_batch(items)]
    relenc_scores = router._relenc_scores(query, fids, spans)
    return [
        (fid, float(rel), float(ver))
        for fid, rel, ver in zip(fids, relenc_scores, verifier_scores)
    ]


def _own_pair(
    pairs: list[tuple[str, float, float]], fid: str
) -> tuple[float, float] | None:
    for fact_id, relenc, verifier in pairs:
        if fact_id == fid:
            return (relenc, verifier)
    return None


def _pair_list(
    pairs: list[tuple[str, float, float]],
) -> list[tuple[float, float]]:
    return [(relenc, verifier) for _, relenc, verifier in pairs]


def _scorer_values(
    pairs: list[tuple[str, float, float]],
    fid: str,
    weight: float,
    *,
    own: bool,
) -> dict[str, float]:
    """Own-fact components, or the max of each scorer over candidates."""
    if own:
        found = _own_pair(pairs, fid)
        if found is None:
            return {"relenc": 0.0, "bge": 0.0, "fused": 0.0}
        relenc, verifier = found
        return {
            "relenc": relenc,
            "bge": verifier,
            "fused": _fuse(relenc, verifier, weight),
        }
    if not pairs:
        return {"relenc": 0.0, "bge": 0.0, "fused": 0.0}
    return {
        "relenc": max(rel for _, rel, _ in pairs),
        "bge": max(ver for _, _, ver in pairs),
        "fused": max(_fuse(rel, ver, weight) for _, rel, ver in pairs),
    }


def _empty_bucket() -> dict[str, list[float]]:
    return {"relenc": [], "bge": [], "fused": []}


def _push(bucket: dict[str, list[float]], values: dict[str, float]) -> None:
    for name in ("relenc", "bge", "fused"):
        bucket[name].append(values[name])


def _surface_texts(fact: dict, *, question: bool | None) -> list[str]:
    """Probe and paraphrases, optionally filtered by question form."""
    raw = [fact.get("probe") or ""]
    paras = fact.get("paraphrases") or []
    if isinstance(paras, str):
        paras = [paras]
    raw.extend(paras)
    single = fact.get("paraphrase")
    if single:
        raw.append(single)
    texts: list[str] = []
    seen: set[str] = set()
    for text in raw:
        text = (text or "").strip()
        if not text or text in seen:
            continue
        if question is not None and is_question_query(text) != question:
            continue
        seen.add(text)
        texts.append(text)
    return texts


def _format_w_q_grid(rows: list[dict], chosen_w: float) -> str:
    lines = ["w_q grid (dev question recall at FPR<=0.05):"]
    header = (
        f"{'w':>6} {'tau_q':>12} {'recall':>10} {'fpr':>10} {'n_pos':>6} {'n_neg':>6}"
    )
    lines.append(header)
    for row in rows:
        mark = "*" if abs(float(row["w"]) - float(chosen_w)) <= 1e-9 else " "
        tau = row["tau_q"]
        tau_s = (
            f"{tau:.4f}"
            if isinstance(tau, (int, float)) and math.isfinite(tau)
            else str(tau)
        )
        lines.append(
            f"{float(row['w']):6.2f} {tau_s:>12} {float(row['recall']):10.4f} "
            f"{float(row['fpr']):10.4f} {int(row['n_pos']):6d} {int(row['n_neg']):6d} {mark}"
        )
    return "\n".join(lines)


def _format_overlap(diag: dict) -> str:
    lines = ["dev score-overlap (near-relation vs positive AUROC):"]
    for mode in ("en_cloze", "en_q", "tr"):
        block = diag.get(mode) or {}
        for scorer in ("relenc", "bge", "fused"):
            cell = block.get(scorer) or {}
            pos = cell.get("positive") or {}
            neg = cell.get("negative") or {}
            lines.append(
                f"  {mode}/{scorer}: pos n={pos.get('n')} mean={pos.get('mean')} "
                f"neg n={neg.get('n')} mean={neg.get('mean')} auroc={cell.get('auroc')}"
            )
    return "\n".join(lines)


def _calibrate_hybrid_on_dev(
    dev: list[dict],
    en_scorer,
    verifier,
    w_cloze: float,
    w_q: float,
    *,
    select_w_q: bool = True,
    tr_map: dict[str, str] | None = None,
    seed: int = SEED,
) -> tuple[dict, dict]:
    """Calibrate cloze tau, question tau, Turkish tau, and ``w_q`` on dev only.

    Question-form negatives (``tau_q``, ``w_q``). For every dev fact, keep
    ``negative`` when it is already a question. Otherwise copy a question
    paraphrase from another dev zsRE fact with a different subject and, where
    both sides have a relation label, a different relation, then substitute
    this fact's subject. Seeded with ``seed``. Score the resulting negatives
    with the forced en_q fusion ``w * relenc + (1 - w) * verifier`` (language
    detection is not consulted) and take the maximum candidate, or 0 when
    Stage-1 is empty. ``tau_q(w) = threshold_fpr(neg, 0.05)``.

    ``w_q`` is chosen on ``{0, 0.25, 0.5, 0.75, 1}``. Positives are the zsRE
    dev question paraphrases (own-fact en_q score). Maximise recall at
    ``tau_q(w)``; tie-break lower dev negative FPR, then ``w`` closest to
    0.5, then the smaller ``w``. ``select_w_q=False`` keeps the supplied
    ``w_q`` and still records the grid. The stored ``tau_q`` is the threshold
    at the weight that is actually used.

    Turkish negatives (``tau_tr``). Replace the subject in each dev negative
    by ``X``, look up ``relenc_tr_map.json``, and write the subject back over
    ``X``. Skip negatives the map does not contain and record coverage. Score
    them with the verifier only. ``tau_tr = min(threshold_fpr(scores, 0.05),
    0.85)``.

    Cloze ``verify_tau``. CounterFact dev negatives (``relation_id is not
    None``), forced en_cloze fusion at ``w_cloze``, same FPR target. This
    does not use ``_query_mode``, so a question-shaped or Turkish-looking
    cloze negative is not scored under another weight.

    The overlap diagnostic scores dev only. en_cloze positives are non-question
    probes and paraphrases; en_q positives are question-form probes and
    paraphrases; tr positives are those probes and paraphrases after the same
    subject-to-``X`` map, skipped when untranslated. Negatives are the
    original other-relation dev negatives, the question-form negatives above,
    and the Turkish negatives above, in that order.
    """
    if tr_map is None:
        tr_map = load_relenc_tr_map()
    router = _build_hybrid(
        dev,
        en_scorer=en_scorer,
        verifier=verifier,
        tau=0.0,
        tau_q=0.0,
        tau_tr=0.0,
        w_cloze=w_cloze,
        w_q=w_q,
    )
    cache: dict[str, list[tuple[str, float, float]]] = {}

    def components(query: str) -> list[tuple[str, float, float]]:
        cached = cache.get(query)
        if cached is None:
            cached = candidate_component_scores(router, query)
            cache[query] = cached
        return cached

    question_built = build_question_form_negatives(dev, seed=seed)
    question_counts = question_negative_counts(question_built)
    question_counts["seed"] = int(seed)

    turkish_items = [
        ((fact.get("negative") or ""), fact.get("subject") or "") for fact in dev
    ]
    turkish = translate_aligned(turkish_items, tr_map)

    cf_cloze_neg: list[float] = []
    pos_pairs: list[tuple[float, float] | None] = []
    neg_pairs: list[list[tuple[float, float]]] = []
    # (mode bucket name, fact index, query, own?)
    # Filled after w_q is known so fused weights are the operating ones.
    cloze_pos: list[tuple[int, str]] = []
    question_pos: list[tuple[int, str]] = []
    cloze_neg: list[str] = []
    question_neg: list[str] = []
    tr_pos: list[tuple[int, str]] = []
    tr_neg: list[str] = []

    for i, fact in enumerate(dev):
        fid = _dev_fid(fact, i)
        subject = fact.get("subject") or ""
        for text in _surface_texts(fact, question=False):
            cloze_pos.append((i, text))
            components(text)
        for text in _surface_texts(fact, question=True):
            question_pos.append((i, text))
            components(text)
        if fact.get("relation_id") is None:
            for text in _question_paraphrases(fact):
                pos_pairs.append(_own_pair(components(text), fid))
        seen_tr: set[str] = set()
        for text in _surface_texts(fact, question=None):
            turkish_text = apply_turkish_map(text, subject, tr_map)
            if turkish_text and turkish_text not in seen_tr:
                seen_tr.add(turkish_text)
                tr_pos.append((i, turkish_text))
                components(turkish_text)
        negative = fact.get("negative") or ""
        if negative:
            cloze_neg.append(negative)
            components(negative)
            if fact.get("relation_id") is not None:
                cf_cloze_neg.append(
                    _scorer_values(components(negative), fid, w_cloze, own=False)[
                        "fused"
                    ]
                )
        turkish_negative = turkish["texts"][i]
        if turkish_negative:
            tr_neg.append(turkish_negative)
            components(turkish_negative)

    for item in question_built:
        text = item["text"]
        if not text:
            continue
        question_neg.append(text)
        neg_pairs.append(_pair_list(components(text)))

    if cf_cloze_neg:
        tau_cloze = float(threshold_fpr(cf_cloze_neg, 0.05))
    else:
        tau_cloze = float(THETA)

    grid_rows = question_grid_rows(pos_pairs, neg_pairs)
    if select_w_q:
        chosen = select_w_q_row(grid_rows)
    else:
        chosen = None
        for row in grid_rows:
            if abs(float(row["w"]) - float(w_q)) <= 1e-9:
                chosen = row
                break
        if chosen is None:
            chosen = question_grid_rows(pos_pairs, neg_pairs, grid=(float(w_q),))[0]
    chosen_w = float(chosen["w"])
    tau_q = float(chosen["tau_q"])

    tr_scores = [
        _scorer_values(components(text), "", 0.0, own=False)["bge"] for text in tr_neg
    ]
    tr_cal = clamp_tau_tr(tr_scores)
    tau_tr = float(tr_cal["tau_tr"])

    def _fill(queries, weight: float, *, own: bool) -> dict[str, list[float]]:
        bucket = _empty_bucket()
        for item in queries:
            if own:
                index, text = item
                fid = _dev_fid(dev[index], index)
                values = _scorer_values(components(text), fid, weight, own=True)
            else:
                text = item
                values = _scorer_values(components(text), "", weight, own=False)
            _push(bucket, values)
        return bucket

    en_cloze = summarize_overlap(
        _fill(cloze_pos, w_cloze, own=True),
        _fill(cloze_neg, w_cloze, own=False),
    )
    en_q = summarize_overlap(
        _fill(question_pos, chosen_w, own=True),
        _fill(question_neg, chosen_w, own=False),
    )
    tr_block = summarize_overlap(
        _fill(tr_pos, 0.0, own=True),
        _fill(tr_neg, 0.0, own=False),
    )
    diagnostic = {
        "populations": {
            "en_cloze_positive": "own-fact non-question probe and paraphrases",
            "en_cloze_negative": "original other-relation dev negatives",
            "en_q_positive": "own-fact question-form probe and paraphrases",
            "en_q_negative": "question-form dev negatives (own or subject-swapped zsRE)",
            "tr_positive": "probe and paraphrases translated via relenc_tr_map",
            "tr_negative": "dev negatives translated via relenc_tr_map",
            "fused": "en_cloze uses w_cloze, en_q uses the selected w_q, tr is verifier-only",
        },
        "en_cloze": {"fused_weight": float(w_cloze), **en_cloze},
        "en_q": {"fused_weight": chosen_w, **en_q},
        "tr": {
            "fused_weight": 0.0,
            "n_translated_positives": len(tr_pos),
            "n_translated_negatives": len(tr_neg),
            "negative_coverage": turkish["coverage"],
            **tr_block,
        },
    }
    calibration = {
        "verify_tau": tau_cloze,
        "tau_q": tau_q,
        "tau_tr": tau_tr,
        "tau_tr_raw": tr_cal["tau_tr_raw"],
        "tau_tr_clamp_applied": tr_cal["clamp_applied"],
        "tau_tr_cap": TAU_TR_CAP,
        "w_cloze": float(w_cloze),
        "w_q": chosen_w,
        "w_q_selected_on_dev": bool(select_w_q),
        "question_dev_recall": chosen["recall"],
        "question_dev_fpr": chosen["fpr"],
        "w_q_grid": grid_rows,
        "question_negatives": question_counts,
        "turkish_negatives": {
            "n_negatives": turkish["n"],
            "n_translated": turkish["n_translated"],
            "coverage": turkish["coverage"],
            "clamp_applied": tr_cal["clamp_applied"],
            "tau_tr_cap": TAU_TR_CAP,
        },
    }
    print(_format_w_q_grid(grid_rows, chosen_w), flush=True)
    print(_format_overlap(diagnostic), flush=True)
    return calibration, diagnostic


def _dig(obj, *keys):
    cur = obj
    for key in keys:
        if not isinstance(cur, dict):
            return None
        cur = cur.get(key)
    return cur


def _sub(a, b):
    if a is None or b is None:
        return None
    try:
        return round(float(a) - float(b), 6)
    except (TypeError, ValueError):
        return None


def promotion_vs_baseline(report: dict) -> dict:
    """Hybrid versus relenc and versus lang_split, recall beside near-routing.

    ``evaluate_promotion_rule`` is unchanged and still compares with relenc.
    This section repeats the comparison for each baseline and always places
    in-scope paraphrase recall next to the E137 near-routing numbers.
    """
    main = report.get("main_test") or {}
    hybrid = main.get("vnext_bge") or {}
    near = _dig(report, "near_neighbor", "e137_fresh", "arms") or {}
    operating = _dig(report, "bmike", "column_a", "operating_point") or {}
    tr_auroc = _dig(report, "bmike", "column_a", "auroc", "tr") or {}
    out = {}
    for baseline in ("relenc", "lang_split"):
        base_main = main.get(baseline) or {}
        minus_key = "minus_relenc" if baseline == "relenc" else "minus_lang_split"
        deltas = hybrid.get(minus_key) or {}
        cf_recall = _dig(hybrid, "counterfact", "paraphrase", "route_correct")
        zs_recall = _dig(hybrid, "zsre", "paraphrase", "route_correct")
        en_h = _dig(operating, "vnext_bge", "right_en_reph")
        en_b = _dig(operating, baseline, "right_en_reph")
        tr_h = _dig(tr_auroc, "vnext_bge", "auroc")
        tr_b = _dig(tr_auroc, baseline, "auroc")
        e137_h = _dig(near, "vnext_bge", "near_routed")
        e137_b = _dig(near, baseline, "near_routed")
        out[baseline] = {
            "counterfact_paraphrase_delta": deltas.get("counterfact_paraphrase"),
            "zsre_paraphrase_delta": deltas.get("zsre_paraphrase"),
            "bmike_en_rephrase": {
                "hybrid": en_h,
                "baseline": en_b,
                "delta": _sub(en_h, en_b),
            },
            "bmike_tr_auroc": {
                "hybrid": tr_h,
                "baseline": tr_b,
                "delta": _sub(tr_h, tr_b),
            },
            "near_and_in_scope": {
                "counterfact_paraphrase_recall": cf_recall,
                "zsre_paraphrase_recall": zs_recall,
                "baseline_counterfact_paraphrase_recall": _dig(
                    base_main, "counterfact", "paraphrase", "route_correct"
                ),
                "baseline_zsre_paraphrase_recall": _dig(
                    base_main, "zsre", "paraphrase", "route_correct"
                ),
                "e137_near_routed_hybrid": e137_h,
                "e137_near_routed_baseline": e137_b,
            },
        }
    return out


def _paraphrase_bootstrap(main_vectors: dict, left: str, right: str) -> dict:
    return {
        "counterfact_paraphrase": paired_bootstrap(
            main_vectors[left]["cf_paraphrase_correct"],
            main_vectors[right]["cf_paraphrase_correct"],
            seed=SEED,
            n_boot=BOOT,
        ),
        "zsre_paraphrase": paired_bootstrap(
            main_vectors[left]["zs_paraphrase_correct"],
            main_vectors[right]["zs_paraphrase_correct"],
            seed=SEED,
            n_boot=BOOT,
        ),
    }


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--w-cloze", type=float, default=0.85)
    ap.add_argument("--w-q", type=float, default=0.50)
    ap.add_argument(
        "--select-w-q",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "Select w_q on the dev question grid (default). "
            "--no-select-w-q keeps --w-q."
        ),
    )
    ap.add_argument("--out", default=str(CONFIRM / "hybrid_router_eval.json"))
    args = ap.parse_args(argv)

    out_path = Path(args.out)
    if out_path.exists():
        ap.error(f"refusing to overwrite {out_path}")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    bundle = load_eval_bundle(smoke=False)
    dev = bundle["dev"]
    cf_test = bundle["cf_test"]
    zs_test = bundle["zs_test"]
    cf_kinds = bundle["cf_kinds"]
    zs_kinds = bundle["zs_kinds"]
    mmlu_arc_queries = bundle["mmlu_arc_queries"]
    bmike_facts = bundle["bmike_facts"]
    bmike_heldout = bundle["bmike_heldout"]
    e142_items = bundle["e142_items"]
    e137_facts = bundle["e137_facts"]
    e137_questions = bundle["e137_questions"]

    bmike_col_a = [{**f, "aliases": []} for f in bmike_facts]
    bmike_col_b = [{**f, "aliases": [f["tr"]["subject"]]} for f in bmike_facts]
    bmike_negs_a = bmike_e3(bmike_col_a)
    bmike_negs_b = _bmike_e3_for_col_b(bmike_col_b)
    hub_facts = build_hub_slice(subject="United States", n_facts=20)

    rng_lat = random.Random(SEED)
    matched_lat_queries = [f["paraphrase"] for f in rng_lat.sample(cf_test, 100)]
    never_lat_queries = rng_lat.sample(mmlu_arc_queries, 100)
    e137_near_idx = [i for i, q in enumerate(e137_questions) if q["kind"] == "near"]
    e137_unif_idx = [i for i, q in enumerate(e137_questions) if q["kind"] == "uniform"]

    en_scorer = build_bi_scorer("relenc", device)
    # relenc-m once: Turkish arm of lang_split and the hybrid shortlist.
    shortlist_scorer = build_bi_scorer("relenc-m", device)
    verifier = build_verifier("vnext_bge", device)

    cal_hyb, dev_overlap = _calibrate_hybrid_on_dev(
        dev,
        en_scorer,
        verifier,
        args.w_cloze,
        args.w_q,
        select_w_q=args.select_w_q,
    )
    print("Hybrid calibration:", cal_hyb, flush=True)

    def make_arm(arm: str, facts: list[dict]):
        if arm == "relenc":
            return _build_router("relenc", facts, tau=THETA, en_scorer=en_scorer)
        if arm == "lang_split":
            return _build_router(
                "lang_split",
                facts,
                tau=THETA,
                en_scorer=en_scorer,
                tr_scorer=shortlist_scorer,
            )
        return _build_hybrid(
            facts,
            en_scorer=en_scorer,
            verifier=verifier,
            tau=cal_hyb["verify_tau"],
            tau_q=cal_hyb["tau_q"],
            tau_tr=cal_hyb["tau_tr"],
            w_cloze=cal_hyb["w_cloze"],
            w_q=cal_hyb["w_q"],
            shortlist_scorer=shortlist_scorer,
        )

    main_test, main_vectors = {}, {}
    bmike_rows_a, bmike_rows_b = {}, {}
    e142_scores, e137_vecs, latency = {}, {}, {}

    for arm in _EVAL_ARMS:
        cf_r = make_arm(arm, cf_test)
        cf_sum, cf_vecs = _eval_dataset_kinds(cf_r, cf_test, cf_kinds)
        zs_r = make_arm(arm, zs_test)
        zs_sum, zs_vecs = _eval_dataset_kinds(zs_r, zs_test, zs_kinds)
        cf_id_map = _id_to_idx_map(cf_test)
        zs_id_map = _id_to_idx_map(zs_test)
        mmlu_cf = [
            _route_index(cf_r, q, cf_id_map)[0] is not None for q in mmlu_arc_queries
        ]
        mmlu_zs = [
            _route_index(zs_r, q, zs_id_map)[0] is not None for q in mmlu_arc_queries
        ]
        mmlu_any = [a or b for a, b in zip(mmlu_cf, mmlu_zs)]
        main_test[arm] = {
            "counterfact": cf_sum,
            "zsre": zs_sum,
            "mmlu_arc": {
                "n": len(mmlu_arc_queries),
                "routed_counterfact": sum(mmlu_cf),
                "routed_zsre": sum(mmlu_zs),
                "routed_any": sum(mmlu_any),
                "rate_any": rate(mmlu_any),
            },
        }
        main_vectors[arm] = {
            "cf_paraphrase_correct": cf_vecs["paraphrase_correct"],
            "zs_paraphrase_correct": zs_vecs["paraphrase_correct"],
            "cf_probe_correct": cf_vecs["probe_correct"],
            "zs_probe_correct": zs_vecs["probe_correct"],
            "cf_e3_routed": cf_vecs["other_relation_E3_routed"],
        }

        bm_a = make_arm(arm, bmike_col_a)
        bmike_rows_a[arm] = _read_bmike_rows(bm_a, bmike_col_a, bmike_negs_a)
        bm_b = make_arm(arm, bmike_col_b)
        bmike_rows_b[arm] = _read_bmike_rows(bm_b, bmike_col_b, bmike_negs_b)

        e142_scores[arm] = _score_e142_arm(
            arm, e142_items, cf_router=cf_r, verifier=verifier
        )

        e137_r = make_arm(arm, e137_facts)
        e137_id_map = _id_to_idx_map(e137_facts)
        e137_all = [
            _route_index(e137_r, q["query"], e137_id_map)[0] is not None
            for q in e137_questions
        ]
        e137_vecs[arm] = {
            "all": e137_all,
            "near": [e137_all[i] for i in e137_near_idx],
            "uniform": [e137_all[i] for i in e137_unif_idx],
        }
        latency[arm] = {
            "gpu": benchmark_latency(
                cf_r, matched_lat_queries, never_lat_queries, device=device, warmup=10
            )
        }
        print(f"arm {arm} complete", flush=True)

    main_test["vnext_bge"]["minus_relenc"] = _paraphrase_bootstrap(
        main_vectors, "vnext_bge", "relenc"
    )
    main_test["vnext_bge"]["minus_lang_split"] = _paraphrase_bootstrap(
        main_vectors, "vnext_bge", "lang_split"
    )

    hub_router = make_arm("vnext_bge", hub_facts)
    hub_res = eval_hub_slice(hub_router, hub_facts)

    bmike_summary = {
        "n_facts": len(bmike_facts),
        "column_a": summarize_bmike_column(
            bmike_rows_a, bmike_col_a, bmike_heldout, seed=SEED, n_boot=BOOT
        ),
        "column_b": summarize_bmike_column(
            bmike_rows_b, bmike_col_b, bmike_heldout, seed=SEED, n_boot=BOOT
        ),
    }
    e142_summary = summarize_e142(e142_scores, e142_items, seed=SEED, n_boot=BOOT)
    e137_summary = {
        "n_facts": len(e137_facts),
        "arms": {
            arm: {
                "near_routed": rate(e137_vecs[arm]["near"]),
                "uniform_routed": rate(e137_vecs[arm]["uniform"]),
                "all_routed": rate(e137_vecs[arm]["all"]),
            }
            for arm in _EVAL_ARMS
        },
    }

    report = {
        "prereg": "SS167_HYBRID",
        "seed": SEED,
        "calibration": {"vnext_bge": cal_hyb},
        "dev_overlap_diagnostic": dev_overlap,
        "main_test": main_test,
        "bmike": bmike_summary,
        "near_neighbor": {"e142": e142_summary, "e137_fresh": e137_summary},
        "hub_slice": {"vnext_bge": hub_res},
        "latency": latency,
    }
    report["promotion_rule"] = evaluate_promotion_rule(report)
    report["promotion_vs_baseline"] = promotion_vs_baseline(report)
    out_path.write_text(json.dumps(report, ensure_ascii=False, indent=1))
    print(json.dumps(report["promotion_rule"], indent=1), flush=True)
    print(json.dumps(report["promotion_vs_baseline"], indent=1), flush=True)
    _release_memory()


if __name__ == "__main__":
    main()
