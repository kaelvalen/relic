"""Whether two prompts about one subject ask for the same relation.

A write needs this to tell an update of a stored fact from a new fact about its subject. Questions
do not: the keys choose for them. Two frozen sentence encoders, one for English and one for Turkish,
both trained offline on relation triplets (entries 76 and 154).
"""

from __future__ import annotations

import re
import unicodedata
from collections import OrderedDict

import numpy as np

ENGLISH = "results/live_learning/confirm/relation_encoder_mpnet"
TURKISH = "results/live_learning/confirm/relation_encoder_mmpnet"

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
    suffix = _TR_SUFFIX_RE.search(text) is not None or _bare_accusative_supported(text)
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


class BiScorer:
    def __init__(
        self,
        model_id: str,
        prefix: str = "",
        device: str = "cuda",
        cache_maxsize: int = 16384,
    ):
        from sentence_transformers import SentenceTransformer

        self.model = SentenceTransformer(model_id, device=device)
        self.prefix = prefix
        self._cache_maxsize = cache_maxsize
        self._cache: OrderedDict[str, np.ndarray] = OrderedDict()

    def clear_cache(self) -> None:
        self._cache.clear()

    def _put(self, key: str, vec: np.ndarray) -> None:
        self._cache[key] = vec
        self._cache.move_to_end(key)
        while len(self._cache) > self._cache_maxsize:
            self._cache.popitem(last=False)

    def prefetch(self, texts, *, trim: bool = True):
        missing = sorted({t for t in texts if t not in self._cache})
        if missing:
            emb = self.model.encode(
                [self.prefix + t for t in missing],
                batch_size=128,
                normalize_embeddings=True,
            )
            for k, v in zip(missing, emb):
                self._cache[k] = v
                self._cache.move_to_end(k)
            if trim:
                while len(self._cache) > self._cache_maxsize:
                    self._cache.popitem(last=False)

    def sims(self, query: str, keys: list[str]) -> list[float]:
        self.prefetch([query, *keys], trim=False)
        q = self._cache[query]
        self._cache.move_to_end(query)
        out = []
        for k in keys:
            v = self._cache[k]
            self._cache.move_to_end(k)
            out.append(float(v @ q))
        while len(self._cache) > self._cache_maxsize:
            self._cache.popitem(last=False)
        return out


class LangSplitScorer:
    """The Turkish encoder for a Turkish prompt, the English one otherwise."""

    def __init__(self, en_scorer, tr_scorer) -> None:
        self.en_scorer, self.tr_scorer = en_scorer, tr_scorer

    def clear_cache(self) -> None:
        self.en_scorer.clear_cache()
        self.tr_scorer.clear_cache()

    def sims(self, query: str, keys: list[str]) -> list[float]:
        scorer = self.tr_scorer if is_turkish_query(query) else self.en_scorer
        return scorer.sims(query, keys)


def default_scorer(device: str = "cuda") -> LangSplitScorer:
    return LangSplitScorer(
        BiScorer(ENGLISH, device=device), BiScorer(TURKISH, device=device)
    )
