"""Pre-registered routing-only evaluation runner for Router vNext (SS164).

Compares four routing arms on identical facts and queries without LLM serving:
  - relenc         : RouterV7 + relenc bi-encoder (tau=0.7501, RELATION_TAU)
  - lang_split     : RouterV7 + deterministic EN/TR LangSplitScorer (plus oracle diagnostic)
  - vnext_bge      : SubjectIndex(morphology=True) + BAAI/bge-reranker-v2-m3
  - vnext_mdeberta : SubjectIndex(morphology=True) + MoritzLaurer/mDeBERTa-v3-base-mnli-xnli

Usage:
  .venv/bin/python experiments/sandbox/live_learning/confirm/router_vnext_eval.py \\
      --prereg SS164 [--arms relenc,lang_split,vnext_bge,vnext_mdeberta] [--device cuda] [--out PATH]
  .venv/bin/python experiments/sandbox/live_learning/confirm/router_vnext_eval.py --smoke
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "text"))

from router_v7_select import threshold_fpr  # noqa: E402
from xling_route import auc as _xling_auc  # noqa: E402
from xling_route import e3 as bmike_e3  # noqa: E402

from relic.router import (  # noqa: E402
    RELATION_TAU,
    BiScorer,
    LangSplitScorer,
    RouterV7,
    SubjectIndex,
    TwoStageRouter,
    make_verifier,
    relation_text,
)
from relic.verifier import RerankerVerifier  # noqa: E402

SEED = 164
BOOT = 10000
SMOKE_BOOT = 200
THETA = 0.7501
CONFIRM = Path("results/live_learning/confirm")
ARMS = ("relenc", "lang_split", "vnext_bge", "vnext_mdeberta", "vnext_qwen3")
VNEXT_VERIFIERS = {
    "vnext_bge": "bge_m3",
    "vnext_mdeberta": "mdeberta_nli",
    "vnext_qwen3": "qwen3_reranker",
}
LIGHTER_PRIORITY = {
    "vnext_mdeberta": 0,
    "vnext_bge": 1,
    "vnext_qwen3": 2,
}
PROMOTION_THRESHOLDS = {
    "en_paraphrase_min_lower": -0.01,
    "mmlu_arc_max_routed": 0,
    "bmike_en_reph_gain_min_lower": 0.15,
    "bmike_tr_auroc_gain_min_lower": 0.30,
    "bmike_col_b_tr_recall_min": 0.75,
    "e142_auroc_gain_min_lower": 0.0,
    "max_gpu_subject_matched_median_ms": 30.0,
    "max_never_routed_median_ms": 1.0,
}

_HUB_TEMPLATES: tuple[tuple[str, str, str, str, tuple[str, str]], ...] = (
    (
        "capital",
        "The capital city of {} is",
        "What is the capital city of {}?",
        "Washington",
        ("Which city serves as the capital of {}?", "Where is the capital of {}?"),
    ),
    (
        "currency",
        "The official currency of {} is",
        "What currency is used in {}?",
        "Dollar",
        ("Which currency is legal tender in {}?", "What money does {} use?"),
    ),
    (
        "anthem",
        "The national anthem of {} is",
        "What is the national anthem of {}?",
        "Star-Spangled Banner",
        ("Which song is the anthem of {}?", "Name the national anthem of {}."),
    ),
    (
        "bird",
        "The national bird of {} is",
        "What is the national bird of {}?",
        "Bald Eagle",
        ("Which bird is the emblem of {}?", "What bird symbolizes {}?"),
    ),
    (
        "continent",
        "The continent containing {} is",
        "Which continent is {} located on?",
        "North America",
        ("What continent does {} belong to?", "On which continent is {}?"),
    ),
    (
        "largest_city",
        "The most populous city in {} is",
        "What is the largest city in {}?",
        "New York",
        ("Which city has the highest population in {}?", "What city is biggest in {}?"),
    ),
    (
        "highest_peak",
        "The highest mountain in {} is",
        "What is the tallest mountain in {}?",
        "Denali",
        ("Which peak is highest in {}?", "What is the summit elevation leader in {}?"),
    ),
    (
        "longest_river",
        "The longest river in {} is",
        "Which river is the longest in {}?",
        "Missouri River",
        (
            "What is the longest river flowing through {}?",
            "Name the longest river of {}.",
        ),
    ),
    (
        "founding_year",
        "The founding year of {} is",
        "In what year was {} founded?",
        "1776",
        ("When was {} established?", "What year marks the independence of {}?"),
    ),
    (
        "legislature",
        "The federal legislature of {} is",
        "What is the national parliament of {} called?",
        "Congress",
        ("Which legislative body governs {}?", "What is the lawmaking assembly of {}?"),
    ),
    (
        "head_residence",
        "The official presidential residence of {} is",
        "Where does the president of {} live?",
        "White House",
        ("What building houses the leader of {}?", "Name the presidential home in {}."),
    ),
    (
        "space_agency",
        "The national space agency of {} is",
        "What is the space agency of {}?",
        "NASA",
        (
            "Which agency runs space exploration for {}?",
            "Name the space program of {}.",
        ),
    ),
    (
        "central_bank",
        "The central bank of {} is",
        "What is the central banking system of {}?",
        "Federal Reserve",
        (
            "Which institution sets monetary policy in {}?",
            "Name the central bank of {}.",
        ),
    ),
    (
        "calling_code",
        "The international telephone code of {} is",
        "What is the country calling code for {}?",
        "+1",
        ("Which dialing prefix belongs to {}?", "What phone code dials {}?"),
    ),
    (
        "tld",
        "The internet top-level domain of {} is",
        "What is the country code domain for {}?",
        ".us",
        ("Which web domain suffix represents {}?", "What is the ccTLD of {}?"),
    ),
    (
        "flower",
        "The national flower of {} is",
        "What is the official floral emblem of {}?",
        "Rose",
        ("Which flower is the national symbol of {}?", "Name the floral emblem of {}."),
    ),
    (
        "tree",
        "The national tree of {} is",
        "What is the official tree of {}?",
        "Oak",
        ("Which tree is the national emblem of {}?", "Name the national tree of {}."),
    ),
    (
        "mammal",
        "The national mammal of {} is",
        "What is the official mammal of {}?",
        "Bison",
        ("Which mammal is the symbol of {}?", "Name the national mammal of {}."),
    ),
    (
        "motto",
        "The official motto of {} is",
        "What is the national motto of {}?",
        "In God We Trust",
        ("Which phrase is the motto of {}?", "State the national motto of {}."),
    ),
    (
        "constitution_city",
        "The constitution of {} was signed in",
        "In which city was the constitution of {} signed?",
        "Philadelphia",
        (
            "Where was the constitution of {} drafted?",
            "Which city hosted the constitutional convention of {}?",
        ),
    ),
)


def rate(xs) -> float | None:
    vals = list(xs)
    return round(float(np.mean(vals)), 4) if vals else None


def auroc(pos, neg) -> float:
    """Mann-Whitney AUROC with average ranks over ties (delegates to xling_route.auc)."""
    pos_arr = np.asarray(pos, dtype=float)
    neg_arr = np.asarray(neg, dtype=float)
    if pos_arr.size == 0 or neg_arr.size == 0:
        return float("nan")
    return float(_xling_auc(pos_arr, neg_arr))


def paired_bootstrap(a, b, *, seed: int = SEED, n_boot: int = BOOT) -> dict:
    """Paired bootstrap of mean(a - b) with two-sided 95% CI and one-sided 95% lower bound."""
    a_arr = np.asarray(a, dtype=float)
    b_arr = np.asarray(b, dtype=float)
    if a_arr.shape != b_arr.shape:
        raise ValueError("paired_bootstrap inputs must have identical shape")
    diff = a_arr - b_arr
    if diff.size == 0:
        return {"diff": None, "ci95": [None, None], "lower_95_one_sided": None}
    rng = np.random.default_rng(seed)
    n = diff.size
    boots = np.empty(n_boot, dtype=float)
    chunk = 1000
    for start in range(0, n_boot, chunk):
        size = min(chunk, n_boot - start)
        idx = rng.integers(0, n, size=(size, n))
        boots[start : start + size] = diff[idx].mean(axis=1)
    return {
        "diff": round(float(diff.mean()), 4),
        "ci95": [
            round(float(np.percentile(boots, 2.5)), 4),
            round(float(np.percentile(boots, 97.5)), 4),
        ],
        "lower_95_one_sided": round(float(np.percentile(boots, 5.0)), 4),
    }


def paired_auroc_bootstrap(
    pos_a,
    neg_a,
    pos_b,
    neg_b,
    *,
    seed: int = SEED,
    n_boot: int = BOOT,
) -> dict:
    """Paired bootstrap of AUROC(pos_a, neg_a) - AUROC(pos_b, neg_b) on identical items."""
    pa = np.asarray(pos_a, dtype=float)
    na = np.asarray(neg_a, dtype=float)
    pb = np.asarray(pos_b, dtype=float)
    nb = np.asarray(neg_b, dtype=float)
    if pa.size != pb.size or na.size != nb.size:
        raise ValueError(
            "Paired AUROC inputs must have matching positive/negative counts"
        )
    if pa.size == 0 or na.size == 0:
        return {"diff": None, "ci95": [None, None], "lower_95_one_sided": None}
    point = auroc(pa, na) - auroc(pb, nb)
    rng = np.random.default_rng(seed)
    boots = np.empty(n_boot, dtype=float)
    for b_idx in range(n_boot):
        ip = rng.integers(0, pa.size, size=pa.size)
        in_ = rng.integers(0, na.size, size=na.size)
        boots[b_idx] = auroc(pa[ip], na[in_]) - auroc(pb[ip], nb[in_])
    return {
        "diff": round(float(point), 4),
        "ci95": [
            round(float(np.percentile(boots, 2.5)), 4),
            round(float(np.percentile(boots, 97.5)), 4),
        ],
        "lower_95_one_sided": round(float(np.percentile(boots, 5.0)), 4),
    }


def single_auroc_bootstrap(pos, neg, *, seed: int = SEED, n_boot: int = BOOT) -> dict:
    """Bootstrap 95% CI for a single AUROC reading."""
    p = np.asarray(pos, dtype=float)
    n = np.asarray(neg, dtype=float)
    if p.size == 0 or n.size == 0:
        return {"auroc": None, "ci95": [None, None]}
    point = auroc(p, n)
    rng = np.random.default_rng(seed)
    boots = np.empty(n_boot, dtype=float)
    for b_idx in range(n_boot):
        ip = rng.integers(0, p.size, size=p.size)
        in_ = rng.integers(0, n.size, size=n.size)
        boots[b_idx] = auroc(p[ip], n[in_])
    return {
        "auroc": round(float(point), 4),
        "ci95": [
            round(float(np.percentile(boots, 2.5)), 4),
            round(float(np.percentile(boots, 97.5)), 4),
        ],
    }


def build_hub_slice(subject: str = "United States", n_facts: int = 20) -> list[dict]:
    """Build ``n_facts`` distinct facts sharing a single hub subject for Stage-1 shortlist testing."""
    facts: list[dict] = []
    for i in range(n_facts):
        if i < len(_HUB_TEMPLATES):
            rel, probe_t, para_t, ans, rw_ts = _HUB_TEMPLATES[i]
            probe = probe_t.format(subject)
            paraphrase = para_t.format(subject)
            rewrites = [t.format(subject) for t in rw_ts]
        else:
            rel = f"property_{i:02d}"
            probe = f"The {rel} of {subject} is"
            paraphrase = f"What is the {rel} of {subject}?"
            ans = f"Value{i:02d}"
            rewrites = [
                f"Which value corresponds to {rel} for {subject}?",
                f"Identify the {rel} of {subject}.",
            ]
        facts.append(
            {
                "id": f"hub_{i:02d}",
                "subject": subject,
                "relation": f"HUB_{i:02d}_{rel}",
                "probe": probe,
                "paraphrase": paraphrase,
                "answer": ans,
                "teach": f"{probe} {ans}.",
                "rewrites": rewrites,
            }
        )
    return facts


def _id_to_idx_map(facts: list[dict]) -> dict[str, int]:
    return {str(f.get("id", f"f{i:04d}")): i for i, f in enumerate(facts)}


def _score_indices(
    router, query: str, id_to_idx: dict[str, int]
) -> tuple[list[int], list[float]]:
    cand, sims = router.score(query)
    if not cand:
        return [], []
    if isinstance(cand[0], str):
        return [id_to_idx[c] for c in cand], [float(s) for s in sims]
    return [int(c) for c in cand], [float(s) for s in sims]


def _route_index(
    router, query: str, id_to_idx: dict[str, int]
) -> tuple[int | None, float]:
    chosen, score = router.route(query)
    if chosen is None:
        return None, float(score)
    if isinstance(chosen, str):
        return id_to_idx[chosen], float(score)
    return int(chosen), float(score)


def eval_hub_slice(router, hub_facts: list[dict]) -> dict:
    """Evaluate shortlist recall, route accuracy, and max Stage-2 candidates on a hub slice."""
    id_to_idx = _id_to_idx_map(hub_facts)
    shortlist_probe, shortlist_para = [], []
    route_probe, route_para = [], []
    max_cand = 0
    for i, f in enumerate(hub_facts):
        c_p, _ = _score_indices(router, f["probe"], id_to_idx)
        max_cand = max(max_cand, len(c_p))
        shortlist_probe.append(i in c_p)
        j_p, _ = _route_index(router, f["probe"], id_to_idx)
        route_probe.append(j_p == i)

        c_q, _ = _score_indices(router, f["paraphrase"], id_to_idx)
        max_cand = max(max_cand, len(c_q))
        shortlist_para.append(i in c_q)
        j_q, _ = _route_index(router, f["paraphrase"], id_to_idx)
        route_para.append(j_q == i)

    return {
        "shortlist_recall_probe": rate(shortlist_probe),
        "shortlist_recall_paraphrase": rate(shortlist_para),
        "route_accuracy_probe": rate(route_probe),
        "route_accuracy_paraphrase": rate(route_para),
        "max_candidates_scored": int(max_cand),
    }


def _as_dict(value) -> dict:
    return value if isinstance(value, dict) else {}


def _as_float(value) -> float | None:
    if isinstance(value, bool) or value is None:
        return None
    try:
        val = float(value)
    except (TypeError, ValueError):
        return None
    return val if math.isfinite(val) else None


def _ci_lower(stat: dict | None, *, one_sided: bool = False) -> float:
    if not isinstance(stat, dict):
        return float("-inf")
    if one_sided:
        lo1 = _as_float(stat.get("lower_95_one_sided"))
        if lo1 is not None:
            return lo1
    ci = stat.get("ci95")
    if isinstance(ci, (list, tuple)) and len(ci) >= 1:
        lo = _as_float(ci[0])
        if lo is not None:
            return lo
    return float("-inf")


def _pairwise_e142_ci(
    pairwise: dict, arm_a: str, arm_b: str
) -> tuple[float, float] | None:
    pw = _as_dict(pairwise)
    direct = _as_dict(pw.get(f"{arm_a}_minus_{arm_b}"))
    ci = direct.get("ci95")
    if isinstance(ci, (list, tuple)) and len(ci) == 2:
        lo, hi = _as_float(ci[0]), _as_float(ci[1])
        if lo is not None and hi is not None:
            return lo, hi
    rev = _as_dict(pw.get(f"{arm_b}_minus_{arm_a}"))
    ci = rev.get("ci95")
    if isinstance(ci, (list, tuple)) and len(ci) == 2:
        lo, hi = _as_float(ci[0]), _as_float(ci[1])
        if lo is not None and hi is not None:
            return -hi, -lo
    return None


def _gpu_median_ms(report: dict, arm: str) -> float:
    gpu = _as_dict(_as_dict(_as_dict(report).get("latency")).get(arm)).get("gpu")
    val = _as_float(_as_dict(_as_dict(gpu).get("subject_matched")).get("median_ms"))
    return val if val is not None else float("inf")


def evaluate_promotion_rule(report: dict) -> dict:
    """Apply the author-pinned promotion criteria and winner tie-breaking rule."""
    rep = _as_dict(report)
    main_test = _as_dict(rep.get("main_test"))
    raw_arms = rep.get("arms")
    if isinstance(raw_arms, (list, tuple)):
        arms_list = list(raw_arms)
    else:
        arms_list = list(main_test.keys())
    candidates = [a for a in arms_list if isinstance(a, str) and a.startswith("vnext_")]

    bmike = _as_dict(rep.get("bmike"))
    col_a = _as_dict(bmike.get("column_a"))
    col_b = _as_dict(bmike.get("column_b"))
    near_nbr = _as_dict(rep.get("near_neighbor"))
    e142 = _as_dict(near_nbr.get("e142"))
    e137 = _as_dict(near_nbr.get("e137_fresh"))
    latency = _as_dict(rep.get("latency"))

    col_a_op = _as_dict(col_a.get("operating_point"))
    col_a_tr = _as_dict(_as_dict(col_a.get("auroc")).get("tr"))
    col_b_op = _as_dict(col_b.get("operating_point"))
    e142_arms = _as_dict(e142.get("arms"))
    e137_arms = _as_dict(e137.get("arms"))

    rel_bmike_en_reph = _as_float(_as_dict(col_a_op.get("relenc")).get("right_en_reph"))
    rel_bmike_tr_auroc = _as_float(_as_dict(col_a_tr.get("relenc")).get("auroc"))
    rel_e142_auroc = _as_float(_as_dict(e142_arms.get("relenc")).get("auroc"))
    rel_e137_near = _as_float(_as_dict(e137_arms.get("relenc")).get("near_routed"))

    per_arm: dict[str, dict] = {}
    passing: list[str] = []

    for arm in candidates:
        m = _as_dict(main_test.get(arm))
        minus = _as_dict(m.get("minus_relenc"))
        en_cf = (
            _ci_lower(minus.get("counterfact_paraphrase"), one_sided=True)
            >= PROMOTION_THRESHOLDS["en_paraphrase_min_lower"]
        )
        en_zs = (
            _ci_lower(minus.get("zsre_paraphrase"), one_sided=True)
            >= PROMOTION_THRESHOLDS["en_paraphrase_min_lower"]
        )
        en_noninferior = bool(en_cf and en_zs)

        mmlu = _as_dict(m.get("mmlu_arc"))
        max_mmlu = PROMOTION_THRESHOLDS["mmlu_arc_max_routed"]
        r_any = _as_float(mmlu.get("routed_any"))
        r_cf = (
            _as_float(mmlu.get("routed_counterfact"))
            if "routed_counterfact" in mmlu
            else 0.0
        )
        r_zs = _as_float(mmlu.get("routed_zsre")) if "routed_zsre" in mmlu else 0.0
        mmlu_zero = bool(
            r_any is not None
            and r_cf is not None
            and r_zs is not None
            and r_any <= max_mmlu
            and r_cf <= max_mmlu
            and r_zs <= max_mmlu
        )

        op_a = _as_dict(col_a_op.get(arm))
        arm_en_reph = _as_float(op_a.get("right_en_reph"))
        bmike_en_gain = bool(
            arm_en_reph is not None
            and rel_bmike_en_reph is not None
            and arm_en_reph > rel_bmike_en_reph
            and _ci_lower(op_a.get("en_reph_minus_relenc"), one_sided=False)
            >= PROMOTION_THRESHOLDS["bmike_en_reph_gain_min_lower"]
        )

        arm_tr_auroc = _as_float(_as_dict(col_a_tr.get(arm)).get("auroc"))
        bmike_tr_gain = bool(
            arm_tr_auroc is not None
            and rel_bmike_tr_auroc is not None
            and arm_tr_auroc > rel_bmike_tr_auroc
            and _ci_lower(col_a_tr.get(f"{arm}_minus_relenc"), one_sided=False)
            >= PROMOTION_THRESHOLDS["bmike_tr_auroc_gain_min_lower"]
        )

        col_b_tr_recall = _as_float(_as_dict(col_b_op.get(arm)).get("right_tr"))
        bmike_col_b = bool(
            col_b_tr_recall is not None
            and col_b_tr_recall >= PROMOTION_THRESHOLDS["bmike_col_b_tr_recall_min"]
        )
        xling_repair = bool(bmike_en_gain and bmike_tr_gain and bmike_col_b)

        arm_e142 = _as_dict(e142_arms.get(arm))
        arm_e142_auroc = _as_float(arm_e142.get("auroc"))
        e142_gain = bool(
            arm_e142_auroc is not None
            and rel_e142_auroc is not None
            and arm_e142_auroc > rel_e142_auroc
            and _ci_lower(arm_e142.get("minus_relenc"), one_sided=False)
            > PROMOTION_THRESHOLDS["e142_auroc_gain_min_lower"]
        )

        arm_e137_near = _as_float(_as_dict(e137_arms.get(arm)).get("near_routed"))
        e137_drop = bool(
            arm_e137_near is not None
            and rel_e137_near is not None
            and arm_e137_near < rel_e137_near
        )
        near_sep = bool(e142_gain and e137_drop)

        gpu_lat = _as_dict(latency.get(arm)).get("gpu")
        if isinstance(gpu_lat, dict):
            subj_ms = _as_float(
                _as_dict(gpu_lat.get("subject_matched")).get("median_ms")
            )
            never_ms = _as_float(_as_dict(gpu_lat.get("never_routed")).get("median_ms"))
            gpu_ok = bool(
                subj_ms is not None
                and subj_ms <= PROMOTION_THRESHOLDS["max_gpu_subject_matched_median_ms"]
            )
            never_ok = bool(
                never_ms is not None
                and never_ms < PROMOTION_THRESHOLDS["max_never_routed_median_ms"]
            )
        else:
            gpu_ok = False
            never_ok = False
        speed_ok = bool(gpu_ok and never_ok)

        passed = bool(
            en_noninferior and mmlu_zero and xling_repair and near_sep and speed_ok
        )
        per_arm[arm] = {
            "checks": {
                "en_paraphrase_cf": en_cf,
                "en_paraphrase_zsre": en_zs,
                "en_noninferior": en_noninferior,
                "mmlu_arc_zero": mmlu_zero,
                "bmike_en_reph_gain": bmike_en_gain,
                "bmike_tr_auroc_gain": bmike_tr_gain,
                "bmike_col_b_tr_recall": bmike_col_b,
                "xling_repair": xling_repair,
                "e142_auroc_gain": e142_gain,
                "e137_fresh_near_drop": e137_drop,
                "near_neighbor_separation": near_sep,
                "gpu_subject_matched_latency": gpu_ok,
                "never_routed_latency": never_ok,
                "speed": speed_ok,
            },
            "passed": passed,
        }
        if passed:
            passing.append(arm)

    winner: str | None = None
    winner_reason = "no_arm_passed"
    if len(passing) == 1:
        winner = passing[0]
        winner_reason = "sole_passing_arm"
    elif len(passing) >= 2:
        pairwise = _as_dict(e142.get("pairwise"))
        undominated: list[str] = []
        dominated_any = False
        for arm in passing:
            beaten = False
            for other in passing:
                if other == arm:
                    continue
                ci = _pairwise_e142_ci(pairwise, other, arm)
                if ci is not None and ci[0] > 0.0:
                    beaten = True
                    dominated_any = True
                    break
            if not beaten:
                undominated.append(arm)
        if len(undominated) == 1 and dominated_any:
            winner = undominated[0]
            winner_reason = "higher_e142_auroc"
        else:
            pool = undominated or passing
            winner = min(
                pool,
                key=lambda a: (
                    LIGHTER_PRIORITY.get(a, 99),
                    _gpu_median_ms(rep, a),
                    a,
                ),
            )
            winner_reason = "faster_lighter_tiebreak"

    return {
        "thresholds": dict(PROMOTION_THRESHOLDS),
        "arms": per_arm,
        "passing_arms": passing,
        "winner": winner,
        "winner_reason": winner_reason,
    }


def build_bi_scorer(which: str, device: str) -> BiScorer:
    """Instantiate a local bi-encoder scorer ('relenc' or 'relenc-m')."""
    if which == "relenc":
        return BiScorer(str(CONFIRM / "relation_encoder_mpnet"), device=device)
    if which == "relenc-m":
        return BiScorer(str(CONFIRM / "relation_encoder_mmpnet"), device=device)
    raise KeyError(f"Unknown bi-encoder {which!r}")


def build_verifier(arm: str, device: str, *, bge_model: str | None = None):
    """Instantiate a Stage-2 FactVerifier for a vnext arm."""
    if arm == "vnext_bge" and bge_model is not None:
        return RerankerVerifier(model_id=bge_model, device=device)
    return make_verifier(VNEXT_VERIFIERS[arm], device=device)


def load_eval_bundle(smoke: bool = False) -> dict:
    """Load all pinned datasets using existing confirm data loaders (no model downloads)."""
    from adapter_only import draw_facts
    from general_eval import prompt as general_prompt
    from label_sheet import routed_items
    from locality_eval import match_raw, other_relation_prompts
    from router_v4_calibrate import build_dev
    from xling_route import load as load_bmike

    raw_cf = json.loads((CONFIRM / "raw/counterfact.json").read_text())
    raw_zs = json.loads((CONFIRM / "raw/zsre.json").read_text())
    cf_test = json.loads((CONFIRM / "external_counterfact_n1000.json").read_text())[
        "facts"
    ]
    zs_test = json.loads((CONFIRM / "external_zsre_n1000.json").read_text())["facts"]

    dev = build_dev(raw_cf, raw_zs, {f["subject"] for f in cf_test + zs_test})
    for i, f in enumerate(dev):
        f.setdefault("id", f"dev_{i:04d}")

    cf_records = match_raw(cf_test, raw_cf)
    e3_cf = [p["query"] for p in other_relation_prompts(cf_records, raw_cf)]
    e2_cf = [r["neighborhood_prompts"][0] for r in cf_records]
    zs_by_src = {item["src"].strip(): item for item in raw_zs}

    gen_keys = {
        k: v["keys"]
        for k, v in json.loads((CONFIRM / "generated_keys.json").read_text())[
            "keys"
        ].items()
    }
    general_rows = json.loads((CONFIRM / "general_eval.json").read_text())["rows"]
    mmlu_arc_queries = [general_prompt(r) for r in general_rows]

    bmike_raw = load_bmike()
    bmike_facts = []
    for i, f in enumerate(bmike_raw):
        ans = f["en"]["alt"]
        bmike_facts.append(
            {
                **f,
                "id": f"bmike_{i:04d}",
                "answer": ans,
                "teach": f"{f['probe']} {ans}",
            }
        )
    bmike_heldout = set(
        json.loads((CONFIRM / "relation_encoder_mpnet/ss76_meta.json").read_text())[
            "heldout_relations"
        ]
    )

    e142_items = routed_items()

    seen = {f["subject"] for fs in draw_facts(150)[0].values() for f in fs}
    e137_facts = draw_facts(400, seed=136, exclude=seen)[0]["cf"]
    e137_questions = [
        q
        for q in json.loads((CONFIRM / "fresh_ladder_questions.json").read_text())
        if q.get("subject_found", True)
    ]

    if smoke:
        dev_cf = [f for f in dev if f["relation_id"] is not None][:20]
        dev_zs = [f for f in dev if f["relation_id"] is None][:20]
        dev = dev_cf + dev_zs
        cf_test = cf_test[:20]
        e2_cf = e2_cf[:20]
        e3_cf = e3_cf[:20]
        zs_test = zs_test[:20]
        mmlu_arc_queries = mmlu_arc_queries[:20]
        bmike_facts = bmike_facts[:20]
        legit_s = [x for x in e142_items if x["label"] == "legit"][:10]
        leak_s = [x for x in e142_items if x["label"] == "leak"][:10]
        e142_items = legit_s + leak_s
        e137_facts = e137_facts[:40]
        kept_ids = {f["id"] for f in e137_facts}
        e137_questions = [
            q for q in e137_questions if q["id"] in kept_ids
        ] or e137_questions[:20]

    cf_kinds = {
        "probe": ([f["probe"] for f in cf_test], True),
        "paraphrase": ([f["paraphrase"] for f in cf_test], True),
        "synthetic_distractor": ([f["distractor"] for f in cf_test], False),
        "neighborhood_E2": (e2_cf, False),
        "other_relation_E3": (e3_cf, False),
    }
    zs_kinds = {
        "probe": ([f["probe"] for f in zs_test], True),
        "paraphrase": ([f["paraphrase"] for f in zs_test], True),
        "synthetic_distractor": ([f["distractor"] for f in zs_test], False),
        "loc_question": ([zs_by_src[f["probe"]]["loc"] for f in zs_test], False),
    }

    return {
        "dev": dev,
        "cf_test": cf_test,
        "zs_test": zs_test,
        "cf_kinds": cf_kinds,
        "zs_kinds": zs_kinds,
        "mmlu_arc_queries": mmlu_arc_queries,
        "bmike_facts": bmike_facts,
        "bmike_heldout": bmike_heldout,
        "e142_items": e142_items,
        "e137_facts": e137_facts,
        "e137_questions": e137_questions,
        "generated_keys": gen_keys,
    }


def _build_router(
    arm: str,
    facts: list[dict],
    *,
    tau: float,
    verifier=None,
    en_scorer=None,
    tr_scorer=None,
    use_rewrites: bool = False,
    rewrites_map: dict[str, list[str]] | None = None,
    shortlist_scorer=None,
    shortlist_k: int = 8,
    force_lang: str | None = None,
):
    if arm == "relenc":
        return RouterV7(facts, en_scorer, tau=tau, relation_tau=RELATION_TAU)
    if arm == "lang_split":
        scorer = LangSplitScorer(en_scorer, tr_scorer, force_lang=force_lang)
        return RouterV7(facts, scorer, tau=tau, relation_tau=RELATION_TAU)
    idx = SubjectIndex(morphology=True)
    for i, f in enumerate(facts):
        fid = str(f.get("id", f"f{i:04d}"))
        entry = {**f, "id": fid}
        if rewrites_map is not None:
            rws = rewrites_map.get(f"{f['subject']}\t{f['probe']}", ())
        else:
            rws = f.get("rewrites", ())
        idx.add(fid, entry, rewrites=rws)
    return TwoStageRouter(
        idx,
        verifier,
        tau=tau,
        shortlist_scorer=shortlist_scorer,
        shortlist_k=shortlist_k,
        use_rewrites=use_rewrites,
    )


def _dev_scores(
    router, dev: list[dict]
) -> tuple[list[tuple[str, float]], list[tuple[str, float]]]:
    id_to_idx = _id_to_idx_map(dev)
    pos, neg = [], []
    for i, f in enumerate(dev):
        part = "counterfact" if f["relation_id"] is not None else "zsre"
        for p in f["paraphrases"]:
            cand, sims = _score_indices(router, p, id_to_idx)
            if cand:
                k = int(np.argmax(sims))
                pos.append((part, sims[k] if cand[k] == i else -np.inf))
            else:
                pos.append((part, -np.inf))
        cand, sims = _score_indices(router, f["negative"], id_to_idx)
        neg.append((part, max(sims) if cand else -np.inf))
    return pos, neg


def calibrate_arm_on_dev(
    arm: str,
    dev: list[dict],
    *,
    verifier=None,
    en_scorer=None,
    tr_scorer=None,
    use_rewrites: bool = False,
    rewrites_map: dict[str, list[str]] | None = None,
) -> dict:
    """Calibrate verify_tau (CF dev E3 FPR <= 0.05) and slot_theta (FPR <= 0.01)."""
    router = _build_router(
        arm,
        dev,
        tau=-np.inf,
        verifier=verifier,
        en_scorer=en_scorer,
        tr_scorer=tr_scorer,
        use_rewrites=use_rewrites,
        rewrites_map=rewrites_map,
    )
    pos, neg = _dev_scores(router, dev)
    pos_all = np.asarray([s for _, s in pos], dtype=float)
    neg_all = np.asarray([s for _, s in neg], dtype=float)
    pos_cf = np.asarray([s for p, s in pos if p == "counterfact"], dtype=float)
    neg_cf = np.asarray([s for p, s in neg if p == "counterfact"], dtype=float)
    pos_zs = np.asarray([s for p, s in pos if p == "zsre"], dtype=float)
    neg_zs = np.asarray([s for p, s in neg if p == "zsre"], dtype=float)

    if arm.startswith("vnext_"):
        verify_tau = threshold_fpr(neg_cf, limit=0.05)
        slot_theta = threshold_fpr(neg_cf, limit=0.01)
    else:
        verify_tau = THETA
        slot_theta = None

    def _finite_auroc(p_arr, n_arr):
        pf = p_arr[np.isfinite(p_arr)]
        nf = n_arr[np.isfinite(n_arr)]
        return round(auroc(pf, nf), 4) if pf.size and nf.size else None

    return {
        "verify_tau": (
            round(float(verify_tau), 6)
            if math.isfinite(verify_tau)
            else float(verify_tau)
        ),
        "slot_theta": (
            round(float(slot_theta), 6)
            if slot_theta is not None and math.isfinite(slot_theta)
            else slot_theta
        ),
        "dev_auroc_pooled": _finite_auroc(pos_all, neg_all),
        "dev_auroc_cf": _finite_auroc(pos_cf, neg_cf),
        "dev_auroc_zsre": _finite_auroc(pos_zs, neg_zs),
        "dev_tpr_at_verify_tau": rate(pos_all >= verify_tau),
        "dev_tpr_cf_at_verify_tau": rate(pos_cf >= verify_tau),
        "dev_tpr_zsre_at_verify_tau": rate(pos_zs >= verify_tau),
        "dev_cf_fpr_at_verify_tau": rate(neg_cf >= verify_tau),
        "dev_cf_fpr_at_slot_theta": (
            rate(neg_cf >= slot_theta) if slot_theta is not None else None
        ),
        "n_dev_pos": int(pos_all.size),
        "n_dev_neg_cf": int(neg_cf.size),
    }


def _eval_dataset_kinds(router, facts: list[dict], kinds: dict) -> tuple[dict, dict]:
    id_to_idx = _id_to_idx_map(facts)
    summary, vectors = {}, {}
    for kind, (queries, own) in kinds.items():
        routed = [_route_index(router, q, id_to_idx)[0] for q in queries]
        routed_flags = [j is not None for j in routed]
        entry = {"routed": rate(routed_flags)}
        vectors[f"{kind}_routed"] = routed_flags
        if own:
            correct_flags = [j == i for i, j in enumerate(routed)]
            entry["route_correct"] = rate(correct_flags)
            vectors[f"{kind}_correct"] = correct_flags
        summary[kind] = entry
    return summary, vectors


def _bmike_e3_for_col_b(facts: list[dict]) -> list[dict]:
    """E3 negatives for BMIKE Column B where TR queries use the fact's TR subject alias."""
    base = bmike_e3(facts)
    out = []
    for f, ng in zip(facts, base):
        g = facts[ng["from"]]
        out.append(
            {
                "en": ng["en"],
                "tr": g["tr"]["src"].replace(g["tr"]["subject"], f["tr"]["subject"]),
                "from": ng["from"],
            }
        )
    return out


def _read_bmike_rows(
    router, facts: list[dict], negs: list[dict], *, tr_router=None
) -> list[dict]:
    """Per-fact BMIKE scores and routes (mirrors xling_route.read; supports oracle TR router)."""
    id_to_idx = _id_to_idx_map(facts)
    r_tr = tr_router if tr_router is not None else router
    rows = []
    for i, (f, ng) in enumerate(zip(facts, negs)):
        row = {}
        for name, q, r in (
            ("en_reph", f["en"]["rephrase"], router),
            ("tr_src", f["tr"]["src"], r_tr),
            ("tr_reph", f["tr"]["rephrase"], r_tr),
        ):
            cand, sims = _score_indices(r, q, id_to_idx)
            j, _ = _route_index(r, q, id_to_idx)
            row[name] = {
                "score": float(sims[cand.index(i)]) if i in cand else None,
                "right": j == i,
            }
        for lang, r in (("en", router), ("tr", r_tr)):
            cand, sims = _score_indices(r, ng[lang], id_to_idx)
            j, _ = _route_index(r, ng[lang], id_to_idx)
            row[f"e3_{lang}"] = {
                "score": float(max(sims)) if cand else None,
                "routed": j is not None,
            }
        rows.append(row)
    return rows


_BMIKE_POS = {"en": ("en_reph",), "tr": ("tr_src", "tr_reph")}


def _bmike_lang_scores(
    rows: list[dict], idx, lang: str
) -> tuple[np.ndarray, np.ndarray]:
    pos = [rows[k][p]["score"] for k in idx for p in _BMIKE_POS[lang]]
    neg = [rows[k][f"e3_{lang}"]["score"] for k in idx]
    return (
        np.array([s for s in pos if s is not None], dtype=float),
        np.array([s for s in neg if s is not None], dtype=float),
    )


def summarize_bmike_column(
    rows_by_arm: dict[str, list[dict]],
    facts: list[dict],
    heldout_relations: set[str],
    *,
    seed: int = SEED,
    n_boot: int = BOOT,
) -> dict:
    """Compute BMIKE found counts, AUROC + paired bootstrap CIs, and operating points."""
    every = list(range(len(facts)))
    held = [k for k in every if facts[k]["relation"] in heldout_relations]

    def _boot_slice(keep: list[int]) -> dict:
        rng = np.random.default_rng(seed)
        base = np.asarray(keep, dtype=int)
        draws = [base[rng.integers(0, len(base), len(base))] for _ in range(n_boot)]
        out: dict[str, dict] = {}
        for lang in _BMIKE_POS:
            point: dict[str, float] = {}
            dist: dict[str, np.ndarray] = {}
            for arm, rows in rows_by_arm.items():
                p_s, n_s = _bmike_lang_scores(rows, base, lang)
                point[arm] = auroc(p_s, n_s)
                dist[arm] = np.array(
                    [auroc(*_bmike_lang_scores(rows, d, lang)) for d in draws],
                    dtype=float,
                )
            lang_out: dict[str, dict] = {}
            for arm in rows_by_arm:
                valid = dist[arm][np.isfinite(dist[arm])]
                lang_out[arm] = {
                    "auroc": (
                        round(point[arm], 4) if math.isfinite(point[arm]) else None
                    ),
                    "ci95": (
                        [
                            round(float(np.percentile(valid, 2.5)), 4),
                            round(float(np.percentile(valid, 97.5)), 4),
                        ]
                        if valid.size
                        else [None, None]
                    ),
                }
            if "relenc" in dist:
                for arm in rows_by_arm:
                    if arm == "relenc":
                        continue
                    diff_dist = dist[arm] - dist["relenc"]
                    valid_d = diff_dist[np.isfinite(diff_dist)]
                    pt_diff = (
                        round(point[arm] - point["relenc"], 4)
                        if math.isfinite(point[arm]) and math.isfinite(point["relenc"])
                        else None
                    )
                    lang_out[f"{arm}_minus_relenc"] = {
                        "diff": pt_diff,
                        "ci95": (
                            [
                                round(float(np.percentile(valid_d, 2.5)), 4),
                                round(float(np.percentile(valid_d, 97.5)), 4),
                            ]
                            if valid_d.size
                            else [None, None]
                        ),
                        "lower_95_one_sided": (
                            round(float(np.percentile(valid_d, 5.0)), 4)
                            if valid_d.size
                            else None
                        ),
                    }
            out[lang] = lang_out
        return out

    found = {
        arm: {k: int(sum(r[k]["score"] is not None for r in rows)) for k in rows[0]}
        for arm, rows in rows_by_arm.items()
    }

    op_point: dict[str, dict] = {}
    rel_rows = rows_by_arm.get("relenc")
    rel_en_vec = [int(r["en_reph"]["right"]) for r in rel_rows] if rel_rows else None
    rel_tr_vec = (
        [
            0.5 * (int(r["tr_src"]["right"]) + int(r["tr_reph"]["right"]))
            for r in rel_rows
        ]
        if rel_rows
        else None
    )

    for arm, rows in rows_by_arm.items():
        en_vec = [int(r["en_reph"]["right"]) for r in rows]
        tr_src_vec = [int(r["tr_src"]["right"]) for r in rows]
        tr_reph_vec = [int(r["tr_reph"]["right"]) for r in rows]
        tr_pool_vec = [0.5 * (a + b) for a, b in zip(tr_src_vec, tr_reph_vec)]
        entry = {
            "right_en_reph": rate(en_vec),
            "right_tr_src": rate(tr_src_vec),
            "right_tr_reph": rate(tr_reph_vec),
            "right_tr": rate(tr_pool_vec),
            "e3_routed_en": rate(r["e3_en"]["routed"] for r in rows),
            "e3_routed_tr": rate(r["e3_tr"]["routed"] for r in rows),
        }
        if rel_en_vec is not None and arm != "relenc":
            entry["en_reph_minus_relenc"] = paired_bootstrap(
                en_vec, rel_en_vec, seed=seed, n_boot=n_boot
            )
            entry["tr_minus_relenc"] = paired_bootstrap(
                tr_pool_vec, rel_tr_vec, seed=seed, n_boot=n_boot
            )
        op_point[arm] = entry

    return {
        "found": found,
        "auroc": _boot_slice(every),
        "auroc_heldout": _boot_slice(held) if len(held) > 1 else None,
        "operating_point": op_point,
    }


def _score_e142_arm(
    arm: str,
    e142_items: list[dict],
    *,
    cf_router=None,
    verifier=None,
) -> list[float]:
    if arm == "relenc":
        return [float(x["score"]) for x in e142_items]
    if arm == "lang_split":
        scores = []
        for x in e142_items:
            cand, sims = cf_router.score(x["question"])
            scores.append(float(max(sims)) if cand else float(x["score"]))
        return scores
    items = [
        {
            "clause": x["question"],
            "entry": {
                "id": f"e142_{k:03d}",
                "subject": "",
                "probe": x["stored_fact"],
                "answer": x["stored_target"],
                "teach": x["stored_fact"],
                "relation": x["relation"],
            },
            "phrasings": [],
            "rewrites": [],
        }
        for k, x in enumerate(e142_items)
    ]
    return [float(s) for s in verifier.score_batch(items)]


def summarize_e142(
    scores_by_arm: dict[str, list[float]],
    e142_items: list[dict],
    *,
    seed: int = SEED,
    n_boot: int = BOOT,
) -> dict:
    """Summarize E142/E148 legit-vs-leak AUROC, pairwise diffs, and 90%-legit operating point."""
    legit_idx = [i for i, x in enumerate(e142_items) if x["label"] == "legit"]
    leak_idx = [i for i, x in enumerate(e142_items) if x["label"] == "leak"]
    arms_out: dict[str, dict] = {}
    rel_scores = scores_by_arm.get("relenc")

    for arm, sc in scores_by_arm.items():
        pos = [sc[i] for i in legit_idx]
        neg = [sc[i] for i in leak_idx]
        info = single_auroc_bootstrap(pos, neg, seed=seed, n_boot=n_boot)
        if rel_scores is not None and arm != "relenc":
            info["minus_relenc"] = paired_auroc_bootstrap(
                pos,
                neg,
                [rel_scores[i] for i in legit_idx],
                [rel_scores[i] for i in leak_idx],
                seed=seed,
                n_boot=n_boot,
            )
        calib = [
            sc[i]
            for i, x in enumerate(e142_items)
            if not x["test_half"] and x["label"] == "legit"
        ]
        tau_90 = float(np.percentile(calib, 10)) if calib else float("nan")
        test_legit = [
            sc[i] < tau_90
            for i, x in enumerate(e142_items)
            if x["test_half"] and x["label"] == "legit"
        ]
        test_leak = [
            sc[i] < tau_90
            for i, x in enumerate(e142_items)
            if x["test_half"] and x["label"] == "leak"
        ]
        rem_legit = rate(test_legit)
        rem_leak = rate(test_leak)
        info["operating_point"] = {
            "tau_90_legit": round(tau_90, 4) if math.isfinite(tau_90) else None,
            "test_n": {"legit": len(test_legit), "leak": len(test_leak)},
            "removed_legit": rem_legit,
            "removed_leak": rem_leak,
            "leak_minus_legit": (
                round(rem_leak - rem_legit, 4)
                if rem_leak is not None and rem_legit is not None
                else None
            ),
        }
        arms_out[arm] = info

    vnext_arms = [a for a in scores_by_arm if a.startswith("vnext_")]
    pairwise: dict[str, dict] = {}
    for i, a in enumerate(vnext_arms):
        for b in vnext_arms[i + 1 :]:
            pairwise[f"{a}_minus_{b}"] = paired_auroc_bootstrap(
                [scores_by_arm[a][k] for k in legit_idx],
                [scores_by_arm[a][k] for k in leak_idx],
                [scores_by_arm[b][k] for k in legit_idx],
                [scores_by_arm[b][k] for k in leak_idx],
                seed=seed,
                n_boot=n_boot,
            )

    return {
        "n": {"legit": len(legit_idx), "leak": len(leak_idx)},
        "arms": arms_out,
        "pairwise": pairwise,
    }


def _sync_device(device: str) -> None:
    if device.startswith("cuda") and torch.cuda.is_available():
        torch.cuda.synchronize()


def _prepare_latency_cache_hooks(router):
    """Return (before_query, after_query) callables forcing a real query miss while keeping static keys cached."""
    verifier = getattr(router, "verifier", None)
    if verifier is not None and hasattr(verifier, "_cache"):
        return (lambda _q: verifier._cache.clear()), (lambda: None)

    scorer = getattr(router, "scorer", None)
    if scorer is None:
        return (lambda _q: None), (lambda: None)

    bi_scorers = []
    if hasattr(scorer, "_cache"):
        bi_scorers.append(scorer)
    for sub in ("en_scorer", "tr_scorer"):
        s = getattr(scorer, sub, None)
        if s is not None and hasattr(s, "_cache"):
            bi_scorers.append(s)

    key_sets = getattr(router, "key_sets", None)
    static_keys: set[str] = set()
    if key_sets is not None:
        all_keys = [k for ks in key_sets for k in ks]
        static_keys = set(all_keys)
        for s in bi_scorers:
            if hasattr(s, "prefetch"):
                s.prefetch(all_keys)

    saved_static: list[tuple[dict, str, object]] = []

    def _before_query(q: str) -> None:
        saved_static.clear()
        for s in bi_scorers:
            for k in list(s._cache):
                if k not in static_keys:
                    del s._cache[k]
        if hasattr(router, "candidates"):
            _, spans = router.candidates(q)
            q_rels = {relation_text(q, sp) for sp in spans}
            for r_text in q_rels:
                for s in bi_scorers:
                    if r_text in s._cache:
                        val = s._cache.pop(r_text)
                        if r_text in static_keys:
                            saved_static.append((s._cache, r_text, val))

    def _after_query() -> None:
        for cache, key, val in saved_static:
            cache.setdefault(key, val)
        saved_static.clear()

    return _before_query, _after_query


def benchmark_latency(
    router,
    matched_queries: list[str],
    never_queries: list[str],
    *,
    device: str,
    warmup: int = 10,
) -> dict:
    """Measure uncached median and IQR routing latency (ms) for matched and never-routed queries."""
    before_query, after_query = _prepare_latency_cache_hooks(router)
    for q in matched_queries[:warmup]:
        before_query(q)
        router.route(q)
        after_query()
    for q in never_queries[:warmup]:
        before_query(q)
        router.route(q)
        after_query()
    _sync_device(device)

    def _measure(queries: list[str]) -> dict:
        times_ms = []
        for q in queries:
            before_query(q)
            _sync_device(device)
            t0 = time.perf_counter()
            router.route(q)
            _sync_device(device)
            t1 = time.perf_counter()
            after_query()
            times_ms.append((t1 - t0) * 1000.0)
        arr = np.asarray(times_ms, dtype=float)
        q1, med, q3, p95 = np.percentile(arr, [25, 50, 75, 95])
        return {
            "median_ms": round(float(med), 4),
            "iqr_ms": [round(float(q1), 4), round(float(q3), 4)],
            "p95_ms": round(float(p95), 4),
            "n": int(arr.size),
        }

    return {
        "subject_matched": _measure(matched_queries),
        "never_routed": _measure(never_queries),
    }


def _release_memory() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--prereg",
        default=None,
        help="Pre-registration entry id (required unless --smoke)",
    )
    ap.add_argument(
        "--arms",
        default=",".join(ARMS),
        help=f"Comma-separated arms from {','.join(ARMS)}",
    )
    ap.add_argument(
        "--device", default="cuda", help="Device for primary evaluation (cuda or cpu)"
    )
    ap.add_argument(
        "--smoke",
        action="store_true",
        help="Fast smoke check with reduced samples and boot=200",
    )
    ap.add_argument("--out", default=None, help="Output JSON path")
    ap.add_argument(
        "--bge-model",
        default=None,
        help="Optional local fine-tuned BGE reranker path for vnext_bge (Phase-2)",
    )
    args = ap.parse_args(argv)

    if not args.smoke and not args.prereg:
        ap.error("--prereg is required unless --smoke")

    arms = [a.strip() for a in args.arms.split(",") if a.strip()]
    if not arms:
        ap.error("at least one arm is required in --arms")
    invalid = [a for a in arms if a not in ARMS]
    if invalid:
        ap.error(f"Unknown arm(s): {invalid}; valid choices: {list(ARMS)}")

    out_path = (
        Path(args.out)
        if args.out
        else CONFIRM
        / ("router_vnext_eval_smoke.json" if args.smoke else "router_vnext_eval.json")
    )
    if not args.smoke and out_path.exists():
        ap.error(f"refusing to overwrite {out_path}")

    n_boot = SMOKE_BOOT if args.smoke else BOOT
    device = args.device
    if device.startswith("cuda") and not torch.cuda.is_available():
        device = "cpu"

    bundle = load_eval_bundle(smoke=args.smoke)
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
    gen_keys = bundle["generated_keys"]

    bmike_col_a = [{**f, "aliases": []} for f in bmike_facts]
    bmike_col_b = [{**f, "aliases": [f["tr"]["subject"]]} for f in bmike_facts]
    bmike_negs_a = bmike_e3(bmike_col_a)
    bmike_negs_b = _bmike_e3_for_col_b(bmike_col_b)

    hub_facts = build_hub_slice(subject="United States", n_facts=20)

    rng_lat = random.Random(SEED)
    lat_k = min(5 if args.smoke else 100, len(cf_test), len(mmlu_arc_queries))
    lat_warmup = 1 if args.smoke else 10
    matched_lat_queries = [f["paraphrase"] for f in rng_lat.sample(cf_test, lat_k)]
    never_lat_queries = rng_lat.sample(mmlu_arc_queries, lat_k)

    calibration: dict[str, dict] = {}
    main_test: dict[str, dict] = {}
    main_vectors: dict[str, dict[str, list[bool]]] = {}
    bmike_rows_a: dict[str, list[dict]] = {}
    bmike_rows_b: dict[str, list[dict]] = {}
    e142_scores: dict[str, list[float]] = {}
    e137_routed_vecs: dict[str, dict[str, list[bool]]] = {}
    rewrite_ablation: dict[str, dict] = {}
    hub_arms: dict[str, dict] = {}
    latency: dict[str, dict] = {}

    e137_near_idx = [i for i, q in enumerate(e137_questions) if q["kind"] == "near"]
    e137_unif_idx = [i for i, q in enumerate(e137_questions) if q["kind"] == "uniform"]

    # Load shortlist bi-encoder on demand only when evaluating vnext hub slice
    shortlist_scorer = None
    if any(a.startswith("vnext_") for a in arms):
        shortlist_scorer = build_bi_scorer("relenc-m", device)

    for arm in arms:
        en_scorer = tr_scorer = verifier = None
        if arm == "relenc":
            en_scorer = build_bi_scorer("relenc", device)
        elif arm == "lang_split":
            en_scorer = build_bi_scorer("relenc", device)
            tr_scorer = shortlist_scorer or build_bi_scorer("relenc-m", device)
        else:
            verifier = (
                build_verifier(arm, device, bge_model=args.bge_model)
                if args.bge_model
                else build_verifier(arm, device)
            )

        # 1. Dev calibration (zero test leakage)
        cal = calibrate_arm_on_dev(
            arm,
            dev,
            verifier=verifier,
            en_scorer=en_scorer,
            tr_scorer=tr_scorer,
            use_rewrites=False,
        )
        calibration[arm] = cal
        tau = float(cal["verify_tau"])

        # 2. CounterFact, zsRE, and MMLU/ARC 1000
        cf_router = _build_router(
            arm,
            cf_test,
            tau=tau,
            verifier=verifier,
            en_scorer=en_scorer,
            tr_scorer=tr_scorer,
        )
        zs_router = _build_router(
            arm,
            zs_test,
            tau=tau,
            verifier=verifier,
            en_scorer=en_scorer,
            tr_scorer=tr_scorer,
        )
        cf_sum, cf_vecs = _eval_dataset_kinds(cf_router, cf_test, cf_kinds)
        zs_sum, zs_vecs = _eval_dataset_kinds(zs_router, zs_test, zs_kinds)

        mmlu_cf = [cf_router.route(q)[0] is not None for q in mmlu_arc_queries]
        mmlu_zs = [zs_router.route(q)[0] is not None for q in mmlu_arc_queries]
        mmlu_any = [a or b for a, b in zip(mmlu_cf, mmlu_zs)]

        main_test[arm] = {
            "counterfact": cf_sum,
            "zsre": zs_sum,
            "mmlu_arc": {
                "n": len(mmlu_arc_queries),
                "routed_counterfact": int(sum(mmlu_cf)),
                "routed_zsre": int(sum(mmlu_zs)),
                "routed_any": int(sum(mmlu_any)),
                "rate_any": rate(mmlu_any),
            },
        }
        main_vectors[arm] = {
            "counterfact_paraphrase": cf_vecs["paraphrase_correct"],
            "counterfact_probe": cf_vecs["probe_correct"],
            "counterfact_E3": cf_vecs["other_relation_E3_routed"],
            "zsre_paraphrase": zs_vecs["paraphrase_correct"],
            "zsre_probe": zs_vecs["probe_correct"],
        }

        # 3. BMIKE-53 Column A & Column B (+ oracle diagnostic for lang_split)
        bm_router_a = _build_router(
            arm,
            bmike_col_a,
            tau=tau,
            verifier=verifier,
            en_scorer=en_scorer,
            tr_scorer=tr_scorer,
        )
        bmike_rows_a[arm] = _read_bmike_rows(bm_router_a, bmike_col_a, bmike_negs_a)

        bm_router_b = _build_router(
            arm,
            bmike_col_b,
            tau=tau,
            verifier=verifier,
            en_scorer=en_scorer,
            tr_scorer=tr_scorer,
        )
        bmike_rows_b[arm] = _read_bmike_rows(bm_router_b, bmike_col_b, bmike_negs_b)

        if arm == "lang_split":
            ora_a_en = _build_router(
                arm,
                bmike_col_a,
                tau=tau,
                en_scorer=en_scorer,
                tr_scorer=tr_scorer,
                force_lang="en",
            )
            ora_a_tr = _build_router(
                arm,
                bmike_col_a,
                tau=tau,
                en_scorer=en_scorer,
                tr_scorer=tr_scorer,
                force_lang="tr",
            )
            bmike_rows_a["lang_split_oracle"] = _read_bmike_rows(
                ora_a_en, bmike_col_a, bmike_negs_a, tr_router=ora_a_tr
            )
            ora_b_en = _build_router(
                arm,
                bmike_col_b,
                tau=tau,
                en_scorer=en_scorer,
                tr_scorer=tr_scorer,
                force_lang="en",
            )
            ora_b_tr = _build_router(
                arm,
                bmike_col_b,
                tau=tau,
                en_scorer=en_scorer,
                tr_scorer=tr_scorer,
                force_lang="tr",
            )
            bmike_rows_b["lang_split_oracle"] = _read_bmike_rows(
                ora_b_en, bmike_col_b, bmike_negs_b, tr_router=ora_b_tr
            )
            del ora_a_en, ora_a_tr, ora_b_en, ora_b_tr

        # 4. E142/E148 labelled items and E137 fresh natural questions
        e142_scores[arm] = _score_e142_arm(
            arm, e142_items, cf_router=cf_router, verifier=verifier
        )

        e137_router = _build_router(
            arm,
            e137_facts,
            tau=tau,
            verifier=verifier,
            en_scorer=en_scorer,
            tr_scorer=tr_scorer,
        )
        e137_all = [
            e137_router.route(q["query"])[0] is not None for q in e137_questions
        ]
        e137_routed_vecs[arm] = {
            "all": e137_all,
            "near": [e137_all[i] for i in e137_near_idx],
            "uniform": [e137_all[i] for i in e137_unif_idx],
        }

        # 5 & 6. Cached-rewrite ablation and synthetic >K hub slice (vnext arms)
        if arm.startswith("vnext_"):
            dev_cf = [f for f in dev if f["relation_id"] is not None]
            cal_rw = calibrate_arm_on_dev(
                arm,
                dev_cf,
                verifier=verifier,
                use_rewrites=True,
                rewrites_map=gen_keys,
            )
            cf_router_rw = _build_router(
                arm,
                cf_test,
                tau=float(cal_rw["verify_tau"]),
                verifier=verifier,
                use_rewrites=True,
                rewrites_map=gen_keys,
            )
            cf_sum_rw, cf_vecs_rw = _eval_dataset_kinds(cf_router_rw, cf_test, cf_kinds)
            del cf_router_rw
            rewrite_ablation[arm] = {
                "without_rewrites": {
                    "verify_tau": cal["verify_tau"],
                    "dev_auroc_cf": cal["dev_auroc_cf"],
                    "dev_tpr_cf": cal["dev_tpr_cf_at_verify_tau"],
                    "test_cf": cf_sum,
                },
                "with_rewrites": {
                    "verify_tau": cal_rw["verify_tau"],
                    "dev_auroc_cf": cal_rw["dev_auroc_cf"],
                    "dev_tpr_cf": cal_rw["dev_tpr_cf_at_verify_tau"],
                    "test_cf": cf_sum_rw,
                },
                "paraphrase_diff_with_minus_without": paired_bootstrap(
                    cf_vecs_rw["paraphrase_correct"],
                    cf_vecs["paraphrase_correct"],
                    seed=SEED,
                    n_boot=n_boot,
                ),
            }

            hub_router = _build_router(
                arm,
                hub_facts,
                tau=tau,
                verifier=verifier,
                shortlist_scorer=shortlist_scorer,
                shortlist_k=8,
                use_rewrites=False,
            )
            hub_arms[arm] = eval_hub_slice(hub_router, hub_facts)
            del hub_router

        # 7. Latency microbenchmark (GPU and/or CPU)
        dev_key = "gpu" if device.startswith("cuda") else "cpu"
        latency[arm] = {
            dev_key: benchmark_latency(
                cf_router,
                matched_lat_queries,
                never_lat_queries,
                device=device,
                warmup=lat_warmup,
            )
        }

        # Release all arm-local routers and model weights before CPU latency check and next arm
        del cf_router, zs_router, bm_router_a, bm_router_b, e137_router
        en_scorer = tr_scorer = verifier = None
        _release_memory()

        if dev_key == "gpu" and not args.smoke:
            cpu_en = (
                build_bi_scorer("relenc", "cpu")
                if arm in ("relenc", "lang_split")
                else None
            )
            cpu_tr = build_bi_scorer("relenc-m", "cpu") if arm == "lang_split" else None
            cpu_ver = (
                (
                    build_verifier(arm, "cpu", bge_model=args.bge_model)
                    if args.bge_model
                    else build_verifier(arm, "cpu")
                )
                if arm.startswith("vnext_")
                else None
            )
            cpu_router = _build_router(
                arm,
                cf_test,
                tau=tau,
                verifier=cpu_ver,
                en_scorer=cpu_en,
                tr_scorer=cpu_tr,
            )
            latency[arm]["cpu"] = benchmark_latency(
                cpu_router,
                matched_lat_queries,
                never_lat_queries,
                device="cpu",
                warmup=lat_warmup,
            )
            del cpu_router, cpu_en, cpu_tr, cpu_ver
            _release_memory()

        print(f"arm {arm} complete", flush=True)

    if shortlist_scorer is not None:
        del shortlist_scorer
        _release_memory()

    # Paired bootstrap vs relenc on main CounterFact & zsRE metrics
    if "relenc" in main_vectors:
        ref = main_vectors["relenc"]
        for arm in arms:
            if arm == "relenc":
                continue
            main_test[arm]["minus_relenc"] = {
                metric: paired_bootstrap(
                    main_vectors[arm][metric], ref[metric], seed=SEED, n_boot=n_boot
                )
                for metric in (
                    "counterfact_paraphrase",
                    "zsre_paraphrase",
                    "counterfact_probe",
                    "zsre_probe",
                    "counterfact_E3",
                )
            }

    # Summarize E137 fresh natural questions
    e137_arms_out: dict[str, dict] = {}
    ref_e137 = e137_routed_vecs.get("relenc")
    for arm in arms:
        vecs = e137_routed_vecs[arm]
        entry = {
            "near_routed": rate(vecs["near"]),
            "near_k": int(sum(vecs["near"])),
            "uniform_routed": rate(vecs["uniform"]),
            "uniform_k": int(sum(vecs["uniform"])),
            "all_routed": rate(vecs["all"]),
        }
        if ref_e137 is not None and arm != "relenc":
            entry["near_minus_relenc"] = paired_bootstrap(
                vecs["near"], ref_e137["near"], seed=SEED, n_boot=n_boot
            )
            entry["uniform_minus_relenc"] = paired_bootstrap(
                vecs["uniform"], ref_e137["uniform"], seed=SEED, n_boot=n_boot
            )
        e137_arms_out[arm] = entry

    bmike_summary = {
        "n_facts": len(bmike_facts),
        "n_heldout_facts": sum(
            1 for f in bmike_facts if f["relation"] in bmike_heldout
        ),
        "column_a": summarize_bmike_column(
            bmike_rows_a, bmike_col_a, bmike_heldout, seed=SEED, n_boot=n_boot
        ),
        "column_b": summarize_bmike_column(
            bmike_rows_b, bmike_col_b, bmike_heldout, seed=SEED, n_boot=n_boot
        ),
    }

    report = {
        "prereg": args.prereg or "smoke",
        "seed": SEED,
        "boot": n_boot,
        "smoke": bool(args.smoke),
        "device": device,
        "arms": arms,
        "calibration": calibration,
        "main_test": main_test,
        "bmike": bmike_summary,
        "near_neighbor": {
            "e142": summarize_e142(e142_scores, e142_items, seed=SEED, n_boot=n_boot),
            "e137_fresh": {
                "n_facts": len(e137_facts),
                "n_questions": {
                    "near": len(e137_near_idx),
                    "uniform": len(e137_unif_idx),
                    "all": len(e137_questions),
                },
                "arms": e137_arms_out,
            },
        },
        "rewrite_ablation": rewrite_ablation,
        "hub_slice": {
            "subject": "United States",
            "n_facts": len(hub_facts),
            "shortlist_k": 8,
            "arms": hub_arms,
        },
        "latency": latency,
    }
    report["promotion_rule"] = evaluate_promotion_rule(report)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, ensure_ascii=False, indent=1))
    print(json.dumps(report["promotion_rule"], indent=1), flush=True)


if __name__ == "__main__":
    main()
