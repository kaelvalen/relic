"""Stage-2 frozen multilingual cross-encoder verifiers and LangSplitScorer."""

from __future__ import annotations

import json
import math
import re
import unicodedata
from collections import OrderedDict
from collections.abc import Sequence
from typing import Protocol, runtime_checkable

import numpy as np

_TURKISH_CHARS = frozenset("çğıöşüÇĞİÖŞÜ")
_TURKISH_WORDS = frozenset(
    {
        "nedir",
        "neydi",
        "nerede",
        "nereden",
        "neresi",
        "neresidir",
        "nereli",
        "nerelidir",
        # Question stem + copula, past copula, plural, or dative. These
        # surfaces are not English words, unlike bare "kim".
        "nerededir",
        "neredeydi",
        "nereye",
        "neresiydi",
        "nerelerde",
        "nerelerden",
        "nerelerdedir",
        "nereliydi",
        "kimlerdir",
        "kimlerdi",
        "kimdi",
        "hangi",
        "hangisidir",
        "hangisi",
        "hangisiydi",
        "hangileri",
        "hangileridir",
        "kim",
        "kimdir",
        "kimi",
        "kimin",
        "dili",
        "dilini",
        "baskenti",
        "başkenti",
        "sahibi",
        "tutuyor",
        "sorumlu",
        "pozisyonunu",
        "aslen",
        "geliyor",
        "geliyordu",
        "geldi",
        "gelmektedir",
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
# "kim" is also a Korean given name and "dili" occurs inside names. They count
# only as supporting evidence, never as a sole reason to call a query Turkish.
_AMBIGUOUS_TURKISH_WORDS = frozenset({"kim", "dili"})
_WORD_RE = re.compile(r"[^\W_]+")
# Turkish possessive/case suffixes written after an apostrophe (Vevo'nun, 037'yi).
# Longer alternatives are listed first. A suffix is supporting evidence only.
# One-letter accusatives ('i/'ı/'u/'ü) are not included: "Davies'" and "Hawai'i"
# would otherwise look like a suffix. See _TR_BARE_ACC_RE.
_TR_SUFFIX_RE = re.compile(
    r"[^\W_]+'(?:nun|nın|nin|nün|dan|den|tan|ten|yi|yı|yu|yü|"
    r"un|ın|ün|in|ya|ye|da|de|ta|te)(?![^\W_])"
)
# Proper-noun accusative. Counted only when a Turkish word follows, so
# "Davies'i kim" counts and "Hawai'i" / "the Davies' house" do not.
_TR_BARE_ACC_RE = re.compile(r"[^\W_]+'(?:ı|i|ü|u)(?![^\W_])")

VERIFIERS: dict[str, tuple[str, str, str | None]] = {
    "bge_m3": ("reranker", "BAAI/bge-reranker-v2-m3", None),
    "mdeberta_nli": ("nli", "MoritzLaurer/mDeBERTa-v3-base-mnli-xnli", None),
    "qwen3_reranker": ("qwen_reranker", "Qwen/Qwen3-Reranker-0.6B", None),
}

DEFAULT_QWEN_INSTRUCTION = (
    "Judge whether the stored fact directly provides the exact answer to the specific "
    "attribute requested by the query. Answer no if the query asks about a different "
    "attribute of the same entity, even if the attributes are closely related (for "
    "example, native language versus languages spoken, birthplace versus citizenship, "
    "or headquarters versus country of origin)."
)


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
        cache_maxsize: int = 4096,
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
        self._cache_maxsize = cache_maxsize
        self._cache: OrderedDict[tuple[str, str], float] = OrderedDict()

    def clear_cache(self) -> None:
        """Drop all cached pair scores (called on revoke/retract to erase text)."""
        self._cache.clear()

    def _make_pair(self, item: dict) -> tuple[str, str]:
        raise NotImplementedError

    def _scores_from_logits(self, raw_outputs, expected: int) -> list[float]:
        raise NotImplementedError

    def score_batch(self, items: list[dict]) -> list[float]:
        """Score candidate items independently with bounded LRU pair caching."""
        if not items:
            return []
        pairs = [self._make_pair(item) for item in items]
        missing = sorted({p for p in pairs if p not in self._cache})
        if missing:
            raw = self.model.predict(missing, batch_size=128, show_progress_bar=False)
            scores = self._scores_from_logits(raw, len(missing))
            for p, s in zip(missing, scores):
                self._cache[p] = s
                self._cache.move_to_end(p)
        out = []
        for p in pairs:
            val = self._cache[p]
            self._cache.move_to_end(p)
            out.append(val)
        while len(self._cache) > self._cache_maxsize:
            self._cache.popitem(last=False)
        return out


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


class QwenRerankerVerifier:
    """Instruction-aware causal reranker scoring sigmoid(logit('yes') - logit('no'))."""

    _PREFIX = (
        "<|im_start|>system\n"
        "Judge whether the Document meets the requirements based on the Query and "
        'the Instruct provided. Note that the answer can only be "yes" or "no".'
        "<|im_end|>\n<|im_start|>user\n"
    )
    _SUFFIX = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"

    def __init__(
        self,
        model_id: str = "Qwen/Qwen3-Reranker-0.6B",
        revision: str | None = None,
        device: str = "cuda",
        fp16: bool = True,
        use_rewrites: bool = True,
        instruction: str = DEFAULT_QWEN_INSTRUCTION,
        batch_size: int = 32,
        max_length: int = 1024,
        cache_maxsize: int = 4096,
        _model=None,
        _tokenizer=None,
    ) -> None:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        if _tokenizer is None or _model is None:
            tok = AutoTokenizer.from_pretrained(
                model_id, revision=revision, padding_side="left"
            )
            kwargs = {}
            if fp16 and device != "cpu":
                kwargs["dtype"] = torch.float16
            model = AutoModelForCausalLM.from_pretrained(
                model_id, revision=revision, **kwargs
            )
            model.to(device)
            model.eval()
        else:
            tok, model = _tokenizer, _model
            tok.padding_side = "left"

        if getattr(tok, "pad_token_id", None) is None:
            tok.pad_token_id = getattr(tok, "eos_token_id", 0)

        cfg = getattr(model, "config", None)
        self.tokenizer = tok
        self.model = model
        self._cfg = cfg
        self.model_id = model_id
        self.revision = getattr(cfg, "_commit_hash", None) or revision
        self.device = device
        self.fp16 = fp16
        self.use_rewrites = use_rewrites
        self.instruction = instruction
        self.batch_size = batch_size
        self.max_length = max_length
        self._yes_id = self._resolve_token_id("yes")
        self._no_id = self._resolve_token_id("no")
        self._cache_maxsize = cache_maxsize
        self._cache: OrderedDict[tuple[str, str], float] = OrderedDict()

    def clear_cache(self) -> None:
        """Drop all cached pair scores (called on revoke/retract to erase text)."""
        self._cache.clear()

    def _resolve_token_id(self, word: str) -> int:
        tid = self.tokenizer.convert_tokens_to_ids(word)
        if isinstance(tid, int) and tid >= 0:
            return tid
        encoded = self.tokenizer.encode(word, add_special_tokens=False)
        if not encoded:
            raise ValueError(f"Tokenizer could not encode {word!r}")
        return int(encoded[-1])

    def config_id(self) -> str:
        """Return deterministic config identifier for state hashing."""
        return json.dumps(
            {
                "kind": "qwen_reranker",
                "model_id": self.model_id,
                "revision": self.revision,
                "instruction": self.instruction,
                "use_rewrites": self.use_rewrites,
            },
            sort_keys=True,
        )

    def _format_prompt(self, clause: str, fact_text: str) -> str:
        return (
            f"{self._PREFIX}"
            f"<Instruct>: {self.instruction}\n"
            f"<Query>: {clause}\n"
            f"<Document>: {fact_text}"
            f"{self._SUFFIX}"
        )

    def _make_pair(self, item: dict) -> tuple[str, str]:
        fact_text = format_fact_text(
            item["entry"],
            item.get("phrasings") or (),
            item.get("rewrites") or (),
            use_rewrites=self.use_rewrites,
        )
        return (item["clause"], fact_text)

    def score_batch(self, items: list[dict]) -> list[float]:
        """Score candidate items independently using yes/no logit differences."""
        import torch

        if not items:
            return []
        pairs = [self._make_pair(item) for item in items]
        missing = sorted({p for p in pairs if p not in self._cache})
        if missing:
            prompts = [self._format_prompt(q, d) for q, d in missing]
            scores: list[float] = []
            with torch.no_grad():
                for start in range(0, len(prompts), self.batch_size):
                    chunk = prompts[start : start + self.batch_size]
                    enc = self.tokenizer(
                        chunk,
                        padding=True,
                        truncation=True,
                        max_length=self.max_length,
                        return_tensors="pt",
                    )
                    enc = {k: v.to(self.device) for k, v in enc.items()}
                    logits = self.model(**enc).logits[:, -1, :].float()
                    diff = logits[:, self._yes_id] - logits[:, self._no_id]
                    scores.extend(_sigmoid(float(x)) for x in diff.cpu().tolist())
            for p, s in zip(missing, scores):
                self._cache[p] = s
                self._cache.move_to_end(p)
        out = []
        for p in pairs:
            val = self._cache[p]
            self._cache.move_to_end(p)
            out.append(val)
        while len(self._cache) > self._cache_maxsize:
            self._cache.popitem(last=False)
        return out


def _turkish_diacritic_evidence(tokens: list[str]) -> bool:
    """True when a Turkish diacritic sits outside a foreign proper noun.

    Diacritics inside a capitalised token are ignored when the query has other
    tokens, unless that token is a known Turkish word. Apostrophe-joined names
    split into a capitalised name and a separate suffix token, so a lowercase
    suffix such as ``nın`` still counts. A query that is only one token, such
    as NFC ``İstanbul``, still uses its diacritics.
    """
    if not tokens:
        return False
    single = len(tokens) == 1
    for tok in tokens:
        if not any(ch in _TURKISH_CHARS for ch in tok):
            continue
        if single or not tok[0].isupper() or tok.lower() in _TURKISH_WORDS:
            return True
    return False


def _unambiguous_turkish_word(tokens: list[str]) -> bool:
    """Lowercase Turkish function word, or a sentence-initial one.

    Title-case tokens match only in first position, so a mid-sentence name
    such as ``Geldi`` is not read as the verb. Ambiguous ``kim`` / ``dili``
    are excluded here.
    """
    for i, tok in enumerate(tokens):
        low = tok.lower()
        if low not in _TURKISH_WORDS or low in _AMBIGUOUS_TURKISH_WORDS:
            continue
        if tok == low or i == 0:
            return True
    return False


def _bare_accusative_supported(text: str) -> bool:
    """True when a one-letter accusative suffix is followed by a Turkish word.

    ``Davies'i kim`` and ``Chilton'u kim`` count. An English plural possessive
    (``Davies' house``, ``Davies' idea``) has no suffix letter. An okina
    spelling (``Hawai'i``) matches the letters but is not followed by a
    Turkish word, so it is not evidence on its own or next to an earlier
    ``kim``.
    """
    for match in _TR_BARE_ACC_RE.finditer(text):
        rest = _WORD_RE.findall(text[match.end() :])
        if rest and rest[0].lower() in _TURKISH_WORDS:
            return True
    return False


def _weak_turkish_signals(text: str, tokens: list[str]) -> int:
    """Count supporting signals that are not enough on their own.

    A lowercase ``kim`` or ``dili`` that is not the first token is one signal
    (both occur in names). A Turkish apostrophe suffix (``Vevo'nun``,
    ``Khottabych'in``, ``037'yi``, or a bare accusative followed by a Turkish
    word) is the other. Two together route to Turkish.
    """
    ambiguous = False
    for i, tok in enumerate(tokens):
        if i == 0 or tok != tok.lower():
            continue
        if tok in _AMBIGUOUS_TURKISH_WORDS:
            ambiguous = True
            break
    suffix = _TR_SUFFIX_RE.search(text) is not None or _bare_accusative_supported(
        text
    )
    return int(ambiguous) + int(suffix)


def is_turkish_query(text: str) -> bool:
    """Decide Turkish from the predicate, not from a foreign proper noun.

    NFC-normalise first. A query is Turkish when any of these holds:

    1. A Turkish diacritic (ç ğ ı ö ş ü and their capitals) appears in a
       lowercase token, in the query's only token, or in a capitalised token
       that is a known Turkish word. Diacritics inside a capitalised name
       (Jürgen, Süreyya, Dalkılıç, Cabeças, Görlitz) do not count once the
       query has another token.
    2. An unambiguous Turkish function or question word is present as a
       lowercase token, or as the first token (``Nerede Paris?``). The list
       includes the ASCII triggers ``neydi``, ``nereden``, ``geliyor``,
       ``geliyordu``, ``geldi``, ``gelmektedir``, ``nereli``, ``nerelidir``,
       ``hangisidir``, ``kimi``, ``dilini``, ``baskenti``, ``sahibi``,
       ``tutuyor``, ``sorumlu``, ``pozisyonunu``, ``aslen``, plus the older
       words such as ``nedir``, ``nerede``, ``hangi``, ``kimdir``.
       Agglutinated interrogatives that are not English words also count,
       including ``nerededir``, ``neredeydi``, ``nereye``, ``kimlerdir``,
       ``kimdi``, ``hangisi`` and ``hangileri``. A capitalised name still
       does not count unless that whole token is on the word list, so
       ``Kız`` and ``Dalkılıç`` stay names.
    3. Two supporting signals agree: a non-initial lowercase ``kim`` or
       ``dili`` (each collides with names, so neither is enough alone) and a
       Turkish apostrophe suffix such as ``'nun`` / ``'in`` / ``'nin``.
       A bare accusative ``'i`` / ``'ı`` / ``'u`` / ``'ü`` counts only when
       the next word is Turkish (``Davies'i kim``). ``Davies' house`` and
       ``Hawai'i`` do not.

    ``LangSplitScorer`` uses this predicate, so the name exception is
    deliberate: an English question about Yasemin Dalkılıç stays English.
    """
    nfc = unicodedata.normalize("NFC", text or "")
    tokens = _WORD_RE.findall(nfc)
    if _turkish_diacritic_evidence(tokens):
        return True
    if _unambiguous_turkish_word(tokens):
        return True
    return _weak_turkish_signals(nfc, tokens) >= 2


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

    def clear_cache(self) -> None:
        for sub in (self.en_scorer, self.tr_scorer):
            fn = getattr(sub, "clear_cache", None)
            if callable(fn):
                fn()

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
    if kind == "qwen_reranker":
        return QwenRerankerVerifier(
            model_id=model_id, revision=revision, device=device, **kwargs
        )
    raise ValueError(f"Unsupported verifier kind {kind!r} for {name!r}")
