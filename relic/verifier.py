"""Stage-2 frozen multilingual cross-encoder verifiers and LangSplitScorer."""

from __future__ import annotations

import json
import math
import re
import unicodedata
from collections.abc import Sequence
from typing import Protocol, runtime_checkable

import numpy as np

_TURKISH_CHARS = frozenset("çğıöşüÇĞİÖŞÜ")
_TURKISH_WORDS = frozenset(
    {
        "nedir",
        "nerede",
        "neresi",
        "neresidir",
        "hangi",
        "kimdir",
        "kimin",
        "kac",
        "nasil",
        "neden",
        "icin",
        "olan",
        "bir",
        "veya",
        "ilgili",
        "hakkinda",
    }
)
_WORD_RE = re.compile(r"[^\W_]+")

VERIFIERS: dict[str, tuple[str, str, str | None]] = {
    "bge_m3": ("reranker", "BAAI/bge-reranker-v2-m3", None),
    "mdeberta_nli": ("nli", "MoritzLaurer/mDeBERTa-v3-base-mnli-xnli", None),
}


def format_fact_text(
    entry: dict,
    phrasings: Sequence[str] = (),
    rewrites: Sequence[str] = (),
    use_rewrites: bool = False,
) -> str:
    """Format a stored fact, its answer, and sorted phrasings/rewrites for a reranker."""
    teach = entry["teach"].strip()
    answer = entry["answer"]
    text = f"{teach} (Answer: {answer})"
    clean_phrasings = sorted({p for p in phrasings if p})
    if clean_phrasings:
        also = "; ".join(f"{p} -> {answer}" for p in clean_phrasings)
        text = f"{text} | Also: {also}"
    if use_rewrites:
        clean_rewrites = sorted({r for r in rewrites if r})
        if clean_rewrites:
            text = f"{text} | Rewrites: {'; '.join(clean_rewrites)}"
    return text


def format_nli_pair(
    clause: str,
    entry: dict,
    phrasings: Sequence[str] = (),
    rewrites: Sequence[str] = (),
    use_rewrites: bool = False,
) -> tuple[str, str]:
    """Format a plural-safe (premise, hypothesis) pair for NLI verification."""
    teach = entry["teach"].strip()
    answer = entry["answer"]
    premise = teach
    clean_phrasings = sorted({p for p in phrasings if p})
    if clean_phrasings:
        premise += "".join(
            f" Alternate phrasing: {p} ({answer})." for p in clean_phrasings
        )
    if use_rewrites:
        clean_rewrites = sorted({r for r in rewrites if r})
        if clean_rewrites:
            premise += "".join(f" Rewrite: {r} ({answer})." for r in clean_rewrites)
    hypothesis = f'"{answer}" is a correct answer to: {clause}'
    return premise, hypothesis


@runtime_checkable
class FactVerifier(Protocol):
    """Interface for Stage-2 candidate verifiers."""

    model_id: str
    revision: str | None

    def config_id(self) -> str:
        """Return a deterministic identifier covering model, revision, and options."""
        ...

    def score_batch(self, items: list[dict]) -> list[float]:
        """Score each candidate dict independently against its query clause."""
        ...


def _sigmoid(x: float) -> float:
    if x >= 0.0:
        return 1.0 / (1.0 + math.exp(-x))
    ex = math.exp(x)
    return ex / (1.0 + ex)


def _extract_config(cross_encoder):
    cfg = getattr(cross_encoder, "config", None)
    if cfg is not None:
        return cfg
    inner = getattr(cross_encoder, "model", None)
    return getattr(inner, "config", None)


def _load_cross_encoder(
    model_id: str,
    revision: str | None,
    device: str,
    fp16: bool,
    **extra_kwargs,
):
    import torch
    from sentence_transformers import CrossEncoder

    kwargs = dict(extra_kwargs)
    if fp16 and device != "cpu":
        kwargs["model_kwargs"] = {"torch_dtype": torch.float16}
    model = CrossEncoder(model_id, revision=revision, device=device, **kwargs)
    cfg = _extract_config(model)
    resolved_revision = getattr(cfg, "_commit_hash", None) or revision
    return model, cfg, resolved_revision


class _CachedCrossVerifier:
    """Shared pair caching and batched CrossEncoder evaluation."""

    def __init__(
        self,
        model_id: str,
        revision: str | None,
        device: str,
        fp16: bool,
        use_rewrites: bool,
        **extra_kwargs,
    ) -> None:
        model, cfg, resolved_revision = _load_cross_encoder(
            model_id, revision, device, fp16, **extra_kwargs
        )
        self.model = model
        self._cfg = cfg
        self.model_id = model_id
        self.revision = resolved_revision
        self.device = device
        self.fp16 = fp16
        self.use_rewrites = use_rewrites
        self._cache: dict[tuple[str, str], float] = {}

    def _make_pair(self, item: dict) -> tuple[str, str]:
        raise NotImplementedError

    def _scores_from_logits(self, raw_outputs, expected: int) -> list[float]:
        raise NotImplementedError

    def score_batch(self, items: list[dict]) -> list[float]:
        """Score candidate items independently with pair-level result caching."""
        if not items:
            return []
        pairs = [self._make_pair(item) for item in items]
        missing = sorted({p for p in pairs if p not in self._cache})
        if missing:
            raw = self.model.predict(missing, batch_size=128, show_progress_bar=False)
            scores = self._scores_from_logits(raw, len(missing))
            self._cache.update(zip(missing, scores))
        return [self._cache[p] for p in pairs]


class RerankerVerifier(_CachedCrossVerifier):
    """Cross-encoder reranker verifier applying sigmoid to raw logits."""

    def __init__(
        self,
        model_id: str = "BAAI/bge-reranker-v2-m3",
        revision: str | None = None,
        device: str = "cuda",
        fp16: bool = True,
        use_rewrites: bool = True,
    ) -> None:
        import torch

        # Disable CrossEncoder's default Sigmoid for num_labels=1 so we apply
        # logistic sigmoid exactly once to raw logits.
        super().__init__(
            model_id=model_id,
            revision=revision,
            device=device,
            fp16=fp16,
            use_rewrites=use_rewrites,
            activation_fn=torch.nn.Identity(),
        )

    def config_id(self) -> str:
        """Return deterministic config identifier for state hashing."""
        return json.dumps(
            {
                "kind": "reranker",
                "model_id": self.model_id,
                "revision": self.revision,
                "use_rewrites": self.use_rewrites,
            },
            sort_keys=True,
        )

    def _make_pair(self, item: dict) -> tuple[str, str]:
        fact_text = format_fact_text(
            item["entry"],
            item.get("phrasings") or (),
            item.get("rewrites") or (),
            use_rewrites=self.use_rewrites,
        )
        return (item["clause"], fact_text)

    def _scores_from_logits(self, raw_outputs, expected: int) -> list[float]:
        logits = np.ravel(np.asarray(raw_outputs, dtype=np.float64))
        if logits.shape[0] != expected:
            raise ValueError(f"Expected {expected} logits, got {logits.shape[0]}")
        return [_sigmoid(float(x)) for x in logits]


class NliVerifier(_CachedCrossVerifier):
    """Cross-encoder NLI verifier returning entailment or entail - contra."""

    def __init__(
        self,
        model_id: str = "MoritzLaurer/mDeBERTa-v3-base-mnli-xnli",
        revision: str | None = None,
        device: str = "cuda",
        fp16: bool = True,
        use_rewrites: bool = True,
        mode: str = "entailment",
    ) -> None:
        if mode not in ("entailment", "entail_minus_contra"):
            raise ValueError(
                f"Unsupported NLI mode {mode!r}; expected 'entailment' or 'entail_minus_contra'"
            )
        super().__init__(
            model_id=model_id,
            revision=revision,
            device=device,
            fp16=fp16,
            use_rewrites=use_rewrites,
        )
        id2label = getattr(self._cfg, "id2label", None) or {}
        label_to_idx = {
            str(label).strip().lower(): int(idx) for idx, label in id2label.items()
        }
        if "entailment" not in label_to_idx:
            raise ValueError(
                f"NLI model {model_id!r} config.id2label missing 'entailment': {id2label!r}"
            )
        self._entail_idx = label_to_idx["entailment"]
        self._contra_idx = label_to_idx.get("contradiction")
        if mode == "entail_minus_contra" and self._contra_idx is None:
            raise ValueError(
                f"NLI model {model_id!r} config.id2label missing 'contradiction': {id2label!r}"
            )
        self.mode = mode

    def config_id(self) -> str:
        """Return deterministic config identifier for state hashing."""
        return json.dumps(
            {
                "kind": "nli",
                "model_id": self.model_id,
                "revision": self.revision,
                "mode": self.mode,
                "use_rewrites": self.use_rewrites,
            },
            sort_keys=True,
        )

    def _make_pair(self, item: dict) -> tuple[str, str]:
        return format_nli_pair(
            item["clause"],
            item["entry"],
            item.get("phrasings") or (),
            item.get("rewrites") or (),
            use_rewrites=self.use_rewrites,
        )

    def _scores_from_logits(self, raw_outputs, expected: int) -> list[float]:
        logits = np.atleast_2d(np.asarray(raw_outputs, dtype=np.float64))
        if logits.shape[0] != expected:
            raise ValueError(f"Expected {expected} NLI rows, got {logits.shape[0]}")
        shifted = logits - logits.max(axis=-1, keepdims=True)
        exp = np.exp(shifted)
        probs = exp / exp.sum(axis=-1, keepdims=True)
        entail = probs[:, self._entail_idx]
        if self.mode == "entail_minus_contra":
            assert self._contra_idx is not None
            return [float(v) for v in (entail - probs[:, self._contra_idx])]
        return [float(v) for v in entail]


def is_turkish_query(text: str) -> bool:
    """Detect Turkish queries via Turkish diacritics or Turkish function words."""
    nfc = unicodedata.normalize("NFC", text)
    if any(ch in _TURKISH_CHARS for ch in nfc):
        return True
    return any(tok in _TURKISH_WORDS for tok in _WORD_RE.findall(nfc.lower()))


class LangSplitScorer:
    """Dispatches similarity scoring between an English and a Turkish scorer."""

    def __init__(self, en_scorer, tr_scorer, force_lang: str | None = None) -> None:
        if force_lang not in (None, "en", "tr"):
            raise ValueError(
                f"force_lang must be None, 'en', or 'tr'; got {force_lang!r}"
            )
        self.en_scorer = en_scorer
        self.tr_scorer = tr_scorer
        self.force_lang = force_lang

    def sims(self, query: str, keys: list[str]) -> list[float]:
        """Compute similarities using the selected language-specific scorer."""
        use_tr = (
            self.force_lang == "tr"
            if self.force_lang is not None
            else is_turkish_query(query)
        )
        scorer = self.tr_scorer if use_tr else self.en_scorer
        return scorer.sims(query, keys)


def make_verifier(name: str, device: str = "cuda", **kwargs) -> FactVerifier:
    """Instantiate a registered FactVerifier by short name."""
    if name not in VERIFIERS:
        raise KeyError(
            f"Unknown verifier {name!r}; expected one of {sorted(VERIFIERS)}"
        )
    kind, model_id, revision = VERIFIERS[name]
    if "revision" in kwargs:
        revision = kwargs.pop("revision")
    if kind == "reranker":
        return RerankerVerifier(
            model_id=model_id, revision=revision, device=device, **kwargs
        )
    if kind == "nli":
        return NliVerifier(
            model_id=model_id, revision=revision, device=device, **kwargs
        )
    raise ValueError(f"Unsupported verifier kind {kind!r} for {name!r}")
