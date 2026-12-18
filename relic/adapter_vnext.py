"""Next-generation per-fact adapter primitives (draft entry 165).

Combines five orthogonal upgrades grounded in RELIC's empirical record and 2025-2026
knowledge-editing literature while preserving Propositions 1-3 (exact removal,
subject-disjoint locality, and write-time atomicity):

1. Localized MLP ``down_proj`` targeting (LocFT-BF, Over-Attention) to avoid attention
   drift and cut storage/swap overhead by 2.6x-5x relative to 28-layer q/v adapters.
2. KLOD bounded training objective (logit-odds hinge + target-excluded non-target KL +
   prefix KL) to prevent over-editing and lower held-out divergence D.
3. Same-subject negative-relation KL anchoring (text counterpart of RELIC's VLM
   ``vlm_contrast.py``) plus store-independent diagonal Fisher regularization (FisherEdit).
4. ALOE-style dead-zone input gate (``ActivationGate``, ~3 KB per entry) that closes on
   unrelated wrong-route queries while staying open on paraphrases.
5. Model-agnostic conformal ``kappa`` gate (``ConformalKappa``) and LadderEdit-style
   adaptive rank ladder (``r=1`` promoted to ``r=2`` only when needed).
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F

from relic.adapters import (
    B_MULT,
    SEED,
    _lora_config,
    _supports_inplace_peft,
    get_delta,
    pack_int8,
)
from relic.ledger import DeltaStore
from relic.router import find_subject

# Localized 6-layer bands spanning 28-layer Qwen2.5-1.5B-Instruct for layer-scan pilots.
LAYER_BANDS: dict[str, list[int]] = {
    "L00_05": list(range(0, 6)),
    "L04_09": list(range(4, 10)),
    "L08_13": list(range(8, 14)),
    "L12_17": list(range(12, 18)),
    "L16_21": list(range(16, 22)),
    "L20_25": list(range(20, 26)),
}

# Adaptive rank ladder: try rank-1 first (half storage), promote to rank-2 if D > kappa
# or edit accuracy fails on a write-time check.
# Tuple: (name, rank, seed, kl_lambda, use_rewrites)
ADAPTIVE_LADDER: tuple[tuple[str, int, int, float, bool], ...] = (
    ("D1", 1, 126, 1.0, True),
    ("D1_L2", 1, 126, 2.0, True),
    ("D2", 2, 126, 1.0, True),
    ("D2_R1", 2, 127, 1.0, True),
    ("D2_L2", 2, 126, 2.0, True),
    ("D2_L4", 2, 126, 4.0, True),
    ("D2_L8", 2, 126, 8.0, True),
    ("D2_A0", 2, 126, 1.0, False),
)

DIVERSE_REWRITE_SYSTEM = "You rewrite factual prompts across styles and languages."
DIVERSE_REWRITE_USER = (
    "Given the incomplete statement or question below, write exactly four different "
    "prompts asking for the exact same fact, one per line without numbering:\n"
    "1. One English cloze completion.\n"
    "2. Two natural English questions.\n"
    "3. One natural Turkish question.\n"
    'Keep the name "{subject}" exactly as written in every line.\n\n{probe}'
)
SYNTACTIC_REWRITE_SYSTEM = "You rewrite factual prompts using varied English syntax."
SYNTACTIC_REWRITE_USER = (
    "Given the incomplete statement or question below, write five different English "
    "prompts asking for the exact same fact, one per line without numbering:\n"
    "1. One short cloze completion.\n"
    "2. One inverted or passive-voice completion.\n"
    "3. Two natural English questions using different wording.\n"
    "4. One context-rich statement ending just before the answer.\n"
    'Keep the exact name "{subject}" in every line.\n\n{probe}'
)
_BULLET = re.compile(r"^\s*(?:[-*•]|\d+[.)])\s*")

# Diverse generic same-subject templates with keyword guards to avoid overlapping the
# edited relation. Used strictly as KL anchors to the frozen base model's own logits.
SUBJECT_NEG_TEMPLATES: tuple[tuple[str, frozenset[str]], ...] = (
    (
        "What year is {subject} associated with?",
        frozenset({"year", "born", "died", "founded"}),
    ),
    (
        "What is {subject}'s primary occupation or role?",
        frozenset({"occupation", "profession", "job", "role", "works", "work"}),
    ),
    (
        "In which country is {subject} located?",
        frozenset(
            {"country", "nation", "citizenship", "located", "capital", "continent"}
        ),
    ),
    (
        "What language is associated with {subject}?",
        frozenset({"language", "tongue", "spoke", "speak", "speaks"}),
    ),
    (
        "Who founded or created {subject}?",
        frozenset(
            {"founded", "founder", "created", "creator", "author", "wrote", "directed"}
        ),
    ),
    (
        "What genre or field is {subject} known for?",
        frozenset({"genre", "field", "sport", "music", "instrument", "plays"}),
    ),
    (
        "Where is the headquarters of {subject}?",
        frozenset(
            {"headquarters", "headquartered", "located", "city", "capital", "formed"}
        ),
    ),
)


def down_proj_spec(layers: list[int] | None, r: int = 2) -> dict:
    """LoRA variant targeting MLP down_proj on a localized set of transformer layers."""
    return {
        "r": r,
        "targets": ["down_proj"],
        "layers": None if layers is None else list(layers),
        "fa": False,
    }


def num_transformer_layers(model) -> int:
    """Detect transformer layer count across raw HuggingFace and PEFT-wrapped models."""
    for obj in (
        getattr(model, "config", None),
        getattr(getattr(model, "base_model", None), "config", None),
        getattr(
            getattr(getattr(model, "base_model", None), "model", None), "config", None
        ),
    ):
        n = getattr(obj, "num_hidden_layers", None)
        if isinstance(n, int) and n > 0:
            return n
    indices = set()
    for name, _ in model.named_modules():
        m = re.search(r"(?:^|\.)layers\.(\d+)(?:\.|$)", name)
        if m:
            indices.add(int(m.group(1)))
    if not indices:
        raise ValueError("Could not determine transformer layer count for model")
    return max(indices) + 1


def depth_down_proj_spec(
    model_or_n_layers,
    *,
    lo: float = 0.70,
    hi: float = 0.92,
    r: int = 2,
) -> dict:
    """Model-agnostic upper-MLP down_proj band covering relative depth ``[lo, hi)``.

    Maps 28-layer Qwen2.5-1.5B cleanly to ``[20, 21, 22, 23, 24, 25]`` (``L20_25``),
    24-layer Qwen2.5-0.5B to ``[17..21]``, and 36-layer Qwen2.5-3B to ``[25..32]``.
    """
    n_layers = (
        int(model_or_n_layers)
        if isinstance(model_or_n_layers, int)
        else num_transformer_layers(model_or_n_layers)
    )
    if n_layers <= 0 or not (0.0 <= lo < hi <= 1.0):
        raise ValueError(f"Invalid depth band n_layers={n_layers}, lo={lo}, hi={hi}")
    start = max(0, min(n_layers - 1, int(round(lo * n_layers))))
    end = max(start + 1, min(n_layers, int(round(hi * n_layers))))
    return down_proj_spec(list(range(start, end)), r=r)


def estimate_int8_bytes(
    hidden_size: int,
    intermediate_size: int,
    n_layers: int,
    r: int = 2,
    targets: tuple[str, ...] = ("down_proj",),
    kv_hidden_size: int | None = None,
) -> int:
    """Exact int8-rows byte size (1B/weight + 2B fp16 scale per row of A and B)."""
    kv_dim = hidden_size if kv_hidden_size is None else kv_hidden_size
    shapes = {
        "down_proj": (hidden_size, intermediate_size),
        "up_proj": (intermediate_size, hidden_size),
        "gate_proj": (intermediate_size, hidden_size),
        "q_proj": (hidden_size, hidden_size),
        "v_proj": (kv_dim, hidden_size),
        "k_proj": (kv_dim, hidden_size),
        "o_proj": (hidden_size, hidden_size),
    }
    per_layer = 0
    for target in targets:
        d_out, d_in = shapes[target]
        # A: (r, d_in), B: (d_out, r)
        a_bytes = r * d_in + r * 2
        b_bytes = d_out * r + d_out * 2
        per_layer += a_bytes + b_bytes
    return per_layer * n_layers


def select_subject_negatives(fact: dict, k: int = 3) -> list[str]:
    """Select up to k same-subject prompts unlikely to overlap the fact's relation."""
    probe_words = set(re.findall(r"[a-z]+", fact["probe"].lower()))
    out: list[str] = []
    for template, guard in SUBJECT_NEG_TEMPLATES:
        if probe_words & guard:
            continue
        out.append(template.format(subject=fact["subject"]))
        if len(out) >= k:
            break
    return out


def parse_diverse_rewrites(
    text: str, probe: str, subject: str, limit: int = 4
) -> list[str]:
    """Parse up to `limit` unique rewrites preserving `subject`."""
    out: list[str] = []
    for line in text.splitlines():
        line = _BULLET.sub("", line).strip().strip('"').strip()
        if not line or line == probe.strip() or line in out:
            continue
        if find_subject(line, subject) is None:
            continue
        out.append(line)
        if len(out) == limit:
            break
    return out


def klod_loss(
    logits: torch.Tensor,
    base_logits: torch.Tensor,
    labels: torch.Tensor,
    attention_mask: torch.Tensor | None = None,
    *,
    alpha: float = 0.85,
    lambda_nt: float = 1.0,
    lambda_prefix: float = 0.5,
    target_loss: str = "hinge",
) -> tuple[torch.Tensor, dict[str, float]]:
    """KLOD / NT-KL distribution-preserving loss (arXiv:2608.27839).

    ``target_loss`` selects the target-position objective:
      - ``"hinge"``: KLOD bounded logit-odds hinge ``relu(log(a/(1-a)) - o_t)``.
      - ``"ce"``: unbounded cross-entropy on target tokens (no hinge) paired with
        non-target KL and prefix KL.
      - ``"hinge_first_ce_tail"``: hinge on the first answer token of each sequence
        and unbounded cross-entropy on continuation tokens (multi-token dates/names).
    """
    if target_loss not in ("hinge", "ce", "hinge_first_ce_tail"):
        raise ValueError(
            "target_loss must be 'hinge', 'ce', or 'hinge_first_ce_tail', "
            f"got {target_loss!r}"
        )
    if target_loss != "ce" and not (0.0 < alpha < 1.0):
        raise ValueError(f"alpha must be in (0, 1), got {alpha!r}")
    shift_logits = logits[:, :-1, :].float()
    shift_base = base_logits[:, :-1, :].detach().float()
    shift_labels = labels[:, 1:]

    target_mask = shift_labels != -100
    if attention_mask is not None:
        valid_mask = attention_mask[:, 1:].bool()
    else:
        valid_mask = torch.ones_like(shift_labels, dtype=torch.bool)
    prefix_mask = valid_mask & ~target_mask

    zero = shift_logits.sum() * 0.0
    l_target = zero
    l_nt = zero
    l_prefix = zero

    if bool(target_mask.any()):
        t_logits = shift_logits[target_mask]  # (N_t, V)
        t_base = shift_base[target_mask]  # (N_t, V)
        t_ids = shift_labels[target_mask]  # (N_t,)
        row_idx = torch.arange(t_ids.numel(), device=t_logits.device)

        masked_cur = t_logits.clone()
        masked_cur[row_idx, t_ids] = float("-inf")

        if target_loss == "ce":
            l_target = F.cross_entropy(t_logits, t_ids)
        else:
            z_a = t_logits[row_idx, t_ids]
            lse_other = torch.logsumexp(masked_cur, dim=-1)
            logit_odds = z_a - lse_other
            margin = math.log(alpha / (1.0 - alpha))
            hinge_vec = F.relu(margin - logit_odds)
            if target_loss == "hinge":
                l_target = hinge_vec.mean()
            else:
                # First target token per sequence gets hinge; continuation tokens get CE
                cum = target_mask.long().cumsum(dim=1)
                first_mask = (target_mask & (cum == 1))[target_mask]
                ce_vec = F.cross_entropy(t_logits, t_ids, reduction="none")
                l_target = torch.where(first_mask, hinge_vec, ce_vec).mean()

        if lambda_nt > 0.0:
            masked_base = t_base.clone()
            masked_base[row_idx, t_ids] = float("-inf")
            log_p0_nt = F.log_softmax(masked_base, dim=-1)
            log_p_nt = F.log_softmax(masked_cur, dim=-1)
            p0_nt = log_p0_nt.exp()
            # Replace 0 * (-inf - -inf) at masked target index with 0
            kl_nt_terms = torch.where(
                torch.isfinite(log_p0_nt), p0_nt * (log_p0_nt - log_p_nt), zero
            )
            l_nt = kl_nt_terms.sum(dim=-1).mean()

    if lambda_prefix > 0.0 and bool(prefix_mask.any()):
        p_logits = shift_logits[prefix_mask]
        p_base = shift_base[prefix_mask]
        log_p0 = F.log_softmax(p_base, dim=-1)
        log_p = F.log_softmax(p_logits, dim=-1)
        l_prefix = (log_p0.exp() * (log_p0 - log_p)).sum(dim=-1).mean()

    total = l_target + lambda_nt * l_nt + lambda_prefix * l_prefix
    parts = {
        "target": float(l_target.detach().item()),
        "non_target_kl": float(l_nt.detach().item()),
        "prefix_kl": float(l_prefix.detach().item()),
    }
    return total, parts


def fisher_penalty(
    model,
    fisher_diag: dict[str, torch.Tensor],
    gamma: float = 1.0,
    adapter_name: str | None = None,
) -> torch.Tensor:
    """FisherEdit quadratic penalty gamma * sum F_k * (Delta W_k)^2 on LoRA updates.

    `fisher_diag` maps normalized LoRA A parameter names (e.g. ``...down_proj.lora_A.default.weight``)
    to a diagonal importance tensor of shape ``(d_out, d_in)`` matching ``B @ A``, or a
    row-wise importance vector of shape ``(d_out,)`` / ``(d_out, 1)``.
    """
    params = dict(model.named_parameters())
    needle = f"lora_A.{adapter_name}" if adapter_name else "lora_A"
    total: torch.Tensor | None = None
    for name, p_a in params.items():
        if needle not in name or not p_a.requires_grad:
            continue
        norm_name = (
            name.replace(f".{adapter_name}.", ".default.") if adapter_name else name
        )
        f_tensor = fisher_diag.get(norm_name)
        if f_tensor is None:
            f_tensor = fisher_diag.get(name)
        if f_tensor is None:
            continue
        p_b = params[name.replace("lora_A", "lora_B")]
        dw = p_b.float() @ p_a.float()
        f_dev = f_tensor.to(device=dw.device, dtype=torch.float32)
        if f_dev.dim() == 1:
            f_dev = f_dev.unsqueeze(1)
        term = (f_dev * dw.pow(2)).sum()
        total = term if total is None else total + term
    if total is None:
        dev = next(model.parameters()).device
        return torch.zeros((), device=dev)
    return gamma * total


def estimate_diagonal_fisher(
    store,
    prompts: list[str],
    targets: tuple[str, ...] = ("down_proj",),
    layers: list[int] | None = None,
) -> dict[str, torch.Tensor]:
    """One-time store-independent diagonal Fisher estimate for frozen base linear layers.

    Uses squared next-token log-probability gradients on generic prompts (FisherEdit).
    Returned keys match ``...<target>.lora_A.default.weight`` for direct use with
    :func:`fisher_penalty`.
    """
    model = store.model
    layer_set = None if layers is None else set(layers)
    selected: dict[str, torch.nn.Parameter] = {}
    for name, mod in model.named_modules():
        if not any(
            name.endswith(t) or name.endswith(f"{t}.base_layer") for t in targets
        ):
            continue
        if layer_set is not None:
            m = re.search(r"\.layers\.(\d+)\.", name)
            if m is None or int(m.group(1)) not in layer_set:
                continue
        weight = getattr(mod, "weight", None)
        if weight is None or not isinstance(weight, torch.nn.Parameter):
            continue
        key = name.removesuffix(".base_layer") + ".lora_A.default.weight"
        selected[key] = weight

    accum = {
        k: torch.zeros_like(w, dtype=torch.float32, device="cpu")
        for k, w in selected.items()
    }
    if not selected or not prompts:
        return accum

    saved_grad = {k: w.requires_grad for k, w in selected.items()}
    try:
        for w in selected.values():
            w.requires_grad_(True)
        model.eval()
        ctx = (
            model.disable_adapter()
            if hasattr(model, "disable_adapter")
            else _nullcontext()
        )
        with ctx:
            for q in prompts:
                model.zero_grad(set_to_none=True)
                logits = store._logits(model, q)
                log_p = F.log_softmax(logits, dim=-1)
                top_tok = int(logits.argmax())
                (-log_p[top_tok]).backward()
                for k, w in selected.items():
                    if w.grad is not None:
                        accum[k] += w.grad.detach().float().cpu().pow(2)
    finally:
        model.zero_grad(set_to_none=True)
        for k, w in selected.items():
            w.requires_grad_(saved_grad[k])

    n = float(len(prompts))
    return {k: v / n for k, v in accum.items()}


class _nullcontext:
    def __enter__(self):
        return None

    def __exit__(self, *exc):
        return False


@dataclass
class ActivationGate:
    """ALOE-style ~3 KB dead-zone input gate attached to a per-fact adapter.

    Given a query's hidden state ``u`` at ``layer``, computes:
        g(u) = clip((cos(u, direction) - gamma) / temp, 0, 1)
    When a wrong route activates this entry on an unrelated query, ``cos(u, direction)``
    falls below ``gamma`` so ``g(u) = 0`` and the base model is preserved.
    """

    direction: torch.Tensor  # unit vector, stored in fp16 (~3 KB for hidden=1536)
    gamma: float
    temp: float = 0.05
    layer: int = 14

    def score(self, hidden: torch.Tensor) -> float:
        h = hidden.detach().float().reshape(-1)
        d = self.direction.to(device=h.device, dtype=torch.float32).reshape(-1)
        denom = float(h.norm().item()) * float(d.norm().item())
        if denom == 0.0:
            return 0.0
        cos = float(torch.dot(h, d).item()) / denom
        if self.temp <= 0.0:
            return 1.0 if cos >= self.gamma else 0.0
        val = (cos - self.gamma) / self.temp
        return float(max(0.0, min(1.0, val)))

    def score_batch(self, hidden: torch.Tensor) -> torch.Tensor:
        """Per-item gate tensor of shape ``(B, 1, 1)`` on ``hidden.device``."""
        h = hidden.detach().float()
        if h.dim() == 1:
            h = h.unsqueeze(0)
        d = self.direction.to(device=h.device, dtype=torch.float32).reshape(-1)
        d_norm = d.norm().clamp_min(1e-12)
        h_norm = h.norm(dim=-1)
        denom = h_norm * d_norm
        dot = h @ d
        cos = torch.where(
            denom > 0, dot / denom.clamp_min(1e-12), torch.zeros_like(dot)
        )
        if self.temp <= 0.0:
            g = (cos >= self.gamma).to(torch.float32)
        else:
            g = ((cos - self.gamma) / self.temp).clamp(0.0, 1.0)
        return g.view(-1, 1, 1)

    def nbytes(self) -> int:
        return int(self.direction.numel() * self.direction.element_size()) + 12


def calibrate_gate(
    pos_vecs: list[torch.Tensor],
    neg_vecs: list[torch.Tensor],
    *,
    layer: int = 14,
    neg_quantile: float = 0.95,
    pos_quantile: float = 0.10,
    margin: float = 0.01,
    min_temp: float = 0.02,
) -> ActivationGate:
    """Calibrate a dead-zone ActivationGate from write-time positive and negative hidden vectors."""
    if not pos_vecs:
        raise ValueError("pos_vecs must be non-empty")
    p_mat = torch.stack([F.normalize(v.float().reshape(-1), dim=0) for v in pos_vecs])
    direction = F.normalize(p_mat.mean(dim=0), dim=0)
    pos_cos = (p_mat @ direction).cpu().numpy()

    if neg_vecs:
        n_mat = torch.stack(
            [F.normalize(v.float().reshape(-1), dim=0) for v in neg_vecs]
        )
        neg_cos = (n_mat @ direction).cpu().numpy()
        neg_hi = float(np.percentile(neg_cos, neg_quantile * 100.0))
        pos_lo = float(np.percentile(pos_cos, pos_quantile * 100.0))
        gap = pos_lo - neg_hi
        if gap > 2.0 * min_temp:
            # Place dead-zone slightly above unrelated negatives while leaving headroom
            # below pos_lo so unseen paraphrases remain open.
            gamma = min(neg_hi + margin, neg_hi + 0.35 * gap)
            temp = max(min_temp, 0.35 * gap)
        else:
            gamma = min(neg_hi + margin, pos_lo - min_temp)
            temp = max(min_temp, abs(pos_lo - gamma))
    else:
        pos_lo = float(np.percentile(pos_cos, pos_quantile * 100.0))
        gamma = pos_lo - 0.10
        temp = max(min_temp, 0.05)

    return ActivationGate(
        direction=direction.half().cpu(),
        gamma=round(float(gamma), 6),
        temp=round(float(temp), 6),
        layer=int(layer),
    )


def gate_to_dict(gate: ActivationGate) -> dict:
    return {
        "direction": gate.direction.half().cpu().clone(),
        "gamma": float(gate.gamma),
        "temp": float(gate.temp),
        "layer": int(gate.layer),
    }


def gate_from_dict(data: dict) -> ActivationGate:
    return ActivationGate(
        direction=data["direction"].half().cpu().clone(),
        gamma=float(data["gamma"]),
        temp=float(data["temp"]),
        layer=int(data["layer"]),
    )


def attach_gate_hooks(
    model,
    gate: ActivationGate,
    *,
    adapter_name: str = "default",
) -> list:
    """Attach forward hooks that scale LoRA B outputs by per-item ``gate.score_batch``.

    The gate tensor of shape ``(B, 1, 1)`` is computed during prompt prefill
    (``seqlen > 1``), using each item's last non-padded token when ``attention_mask`` is
    supplied, and reused across cached decode steps (``seqlen == 1``) of the same batch.
    """
    state: dict = {"g": None, "mask": None}
    handles = []

    gate_mod = None
    for name, mod in model.named_modules():
        if re.search(rf"(?:^|\.)layers\.{gate.layer}$", name):
            gate_mod = mod
            break
    if gate_mod is None:
        raise ValueError(
            f"Could not find transformer layer {gate.layer} for ActivationGate"
        )

    def _capture_mask(_mod, args, kwargs):
        state["mask"] = kwargs.get("attention_mask") if kwargs else None
        inp_ids = kwargs.get("input_ids") if kwargs else None
        if inp_ids is None and args and isinstance(args[0], torch.Tensor):
            inp_ids = args[0]
        if isinstance(inp_ids, torch.Tensor) and inp_ids.dim() >= 2:
            prev_g = state["g"]
            if inp_ids.shape[1] > 1 or (
                prev_g is not None and prev_g.shape[0] != inp_ids.shape[0]
            ):
                state["g"] = None

    handles.append(model.register_forward_pre_hook(_capture_mask, with_kwargs=True))

    def _read_gate(_mod, _inp, out):
        hs = out[0] if isinstance(out, tuple) else out
        if hs.dim() != 3:
            return
        bsz, seqlen, _ = hs.shape
        prev_g = state["g"]
        if seqlen > 1 or prev_g is None or prev_g.shape[0] != bsz:
            mask = state.get("mask")
            if (
                mask is not None
                and mask.dim() == 2
                and mask.shape[0] == bsz
                and mask.shape[1] == seqlen
            ):
                pos = torch.arange(seqlen, device=mask.device).unsqueeze(0)
                last_pos = (
                    torch.where(mask.bool(), pos, torch.zeros_like(pos))
                    .max(dim=1)
                    .values
                )
                last_h = hs[torch.arange(bsz, device=hs.device), last_pos]
            else:
                last_h = hs[:, -1, :]
            state["g"] = gate.score_batch(last_h)

    handles.append(gate_mod.register_forward_hook(_read_gate))

    def _scale_lora(_m, _inp, out):
        g = state["g"]
        if g is None:
            return out
        g_cast = g.to(device=out.device, dtype=out.dtype)
        if out.dim() == 2 and g_cast.shape[0] == out.shape[0]:
            return out * g_cast.view(-1, 1)
        return out * g_cast

    suffix = f"lora_B.{adapter_name}"
    for name, mod in model.named_modules():
        if name.endswith(suffix):
            handles.append(mod.register_forward_hook(_scale_lora))
    return handles


class ConformalKappa:
    """Model-agnostic finite-sample conformal divergence gate (Bates et al., 2021).

    Replaces a fixed constant like ``0.968`` (calibrated on Qwen2.5-1.5B only) with a
    calibration distribution of clean adapter divergences for the active base model.
    """

    def __init__(self, cal_divergences: list[float], alpha: float = 0.01) -> None:
        if not cal_divergences:
            raise ValueError("cal_divergences must be non-empty")
        if not (0.0 < alpha < 1.0):
            raise ValueError(f"alpha must be in (0, 1), got {alpha!r}")
        self.cal = np.sort(np.asarray(cal_divergences, dtype=float))
        self.alpha = float(alpha)

    def p_value(self, d: float) -> float:
        """Finite-sample conformal p-value: smaller means more anomalous."""
        if not math.isfinite(d):
            return 0.0
        n = self.cal.size
        ge = int(np.sum(self.cal >= d))
        return float((1 + ge) / (n + 1))

    def threshold(self) -> float:
        """Exact conformal rejection threshold corresponding to level `alpha`."""
        n = self.cal.size
        rank = math.ceil((1.0 - self.alpha) * (n + 1))
        idx = min(max(rank - 1, 0), n - 1)
        return float(self.cal[idx])

    def accepts(self, d: float) -> bool:
        """True iff `d` is finite and within the finite-sample conformal threshold."""
        if not math.isfinite(d):
            return False
        return self.p_value(d) > self.alpha


def train_adapter_vnext(
    store,
    spec: dict,
    pairs: list[tuple[str, str]],
    *,
    b_mult: float = B_MULT,
    seed: int = SEED,
    loss_mode: str = "klod",
    alpha: float = 0.85,
    lambda_nt: float = 1.0,
    lambda_prefix: float = 0.5,
    target_loss: str = "hinge",
    subject_neg_prompts: list[str] | None = None,
    lambda_subj_neg: float = 1.0,
    fisher_diag: dict[str, torch.Tensor] | None = None,
    lambda_fisher: float = 0.0,
    pack: bool = True,
) -> dict:
    """Train a localized adapter with KLOD, same-subject negative KL, and Fisher penalty.

    Uses in-place PEFT adapter attachment on ``store.model`` when supported, avoiding
    any 3 GB base-model reload. Returns an int8-rows packed record when ``pack=True``,
    or raw fp32 delta dict otherwise.
    """
    if loss_mode not in ("klod", "ce"):
        raise ValueError(f"loss_mode must be 'klod' or 'ce', got {loss_mode!r}")

    inplace = _supports_inplace_peft(store, proj=None)
    if inplace:
        m = store.model
        adapter_name = "__train_vnext__"
        if adapter_name in getattr(m, "peft_config", {}):
            m.delete_adapter(adapter_name)
        torch.manual_seed(seed)
        m.add_adapter(adapter_name, _lora_config(spec))
        m.set_adapter(adapter_name)
    else:
        from relic.adapters import make_variant
        from relic.model import load_model

        base = load_model(store.model_name)[1]
        m = make_variant(base, spec, seed)
        adapter_name = None

    try:
        a_needle = f"lora_A.{adapter_name}" if adapter_name else "lora_A"
        b_needle = f"lora_B.{adapter_name}" if adapter_name else "lora_B"
        a = [p for n, p in m.named_parameters() if a_needle in n and p.requires_grad]
        b = [p for n, p in m.named_parameters() if b_needle in n and p.requires_grad]
        groups = [{"params": b, "lr": b_mult * store.lr}]
        if a:
            groups.insert(0, {"params": a, "lr": store.lr})
        opt = torch.optim.AdamW(groups)

        dev = next(m.parameters()).device
        batch_ids, mask, labels = store._prepare_pair_batch(pairs, dev)
        neg_prompts = list(subject_neg_prompts or ())
        kl_prepared = (
            store._prepare_anchor_batch(store.kl_prompts, dev)
            if store.kl_lambda and store.kl_prompts
            else None
        )
        neg_prepared = (
            store._prepare_anchor_batch(neg_prompts, dev)
            if lambda_subj_neg > 0.0 and neg_prompts
            else None
        )

        m.eval()
        with torch.no_grad(), m.disable_adapter():
            pair_base_logits = (
                m(input_ids=batch_ids, attention_mask=mask).logits.detach()
                if loss_mode == "klod"
                else None
            )
            if kl_prepared is not None:
                kl_base = (
                    store._cached_base_logits(store.kl_prompts)
                    if m is store.model
                    else store._logits_prepared(m, kl_prepared)
                )
            else:
                kl_base = []
            neg_base = (
                store._logits_prepared(m, neg_prepared)
                if neg_prepared is not None
                else []
            )

        m.train()
        for _ in range(store.steps):
            if loss_mode == "klod":
                cur_logits = m(input_ids=batch_ids, attention_mask=mask).logits
                loss, _ = klod_loss(
                    cur_logits,
                    pair_base_logits,
                    labels,
                    attention_mask=mask,
                    alpha=alpha,
                    lambda_nt=lambda_nt,
                    lambda_prefix=lambda_prefix,
                    target_loss=target_loss,
                )
            else:
                loss = m(input_ids=batch_ids, attention_mask=mask, labels=labels).loss

            if kl_prepared is not None and kl_base:
                cur_kl = store._logits_prepared(m, kl_prepared)
                kl = sum(
                    DeltaStore._forward_kl(c_l, b_l)
                    for c_l, b_l in zip(cur_kl, kl_base)
                ) / len(kl_base)
                loss = loss + store.kl_lambda * kl

            if neg_prepared is not None and neg_base:
                cur_neg = store._logits_prepared(m, neg_prepared)
                neg_kl = sum(
                    DeltaStore._forward_kl(c_l, b_l)
                    for c_l, b_l in zip(cur_neg, neg_base)
                ) / len(neg_base)
                loss = loss + lambda_subj_neg * neg_kl

            if fisher_diag and lambda_fisher > 0.0:
                loss = loss + fisher_penalty(
                    m, fisher_diag, gamma=lambda_fisher, adapter_name=adapter_name
                )

            loss.backward()
            opt.step()
            opt.zero_grad()

        m.eval()
        delta = get_delta(m, adapter_name=adapter_name)
    finally:
        if inplace:
            if "default" in getattr(m, "peft_config", {}):
                m.set_adapter("default")
            if adapter_name in getattr(m, "peft_config", {}):
                m.delete_adapter(adapter_name)
        else:
            del m
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    return pack_int8(delta) if pack else delta
