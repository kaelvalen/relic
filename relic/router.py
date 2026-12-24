"""The router: which stored entry, if any, answers a query.

Router v4 (prereg SS66): full-subject entity match, clause scoping, relation keys.

v3 compared the embedding of the whole query with the embedding of the edit prompt, so
subject and relation were entangled. v4 separates them:

1. entity filter: an exact normalized subject match on word boundaries, otherwise an
   approximate match that aligns ALL subject tokens to consecutive query tokens; every
   fact with the matched subject is a candidate (siblings are kept);
2. clause scoping: only the sentence that contains the matched subject is used;
3. relation key: the subject span is replaced by a placeholder in the clause and in the
   fact's edit prompt, and the frozen sentence encoder compares these relation texts.

The router has no trainable parameters; tau is calibrated on a disjoint dev split.

Router v7 (prereg SS75): router v4 with a pluggable relation scorer and optional
generated keys. The relation text of the query clause is compared with every key of a
candidate; the candidate's score is the maximum. Scorers are frozen bi-encoders (cosine)
or a frozen cross-encoder (pair score). The default router is v7 with the relation
encoder trained in SS76.
"""

from __future__ import annotations

import re
from collections import OrderedDict

import numpy as np

PLACEHOLDER = "X"
_SENTENCE_END = re.compile(r"[.!?;]")


def _osa(a: str, b: str) -> int:
    """Optimal string alignment (adjacent transposition counts as 1)."""
    la, lb = len(a), len(b)
    d = [[0] * (lb + 1) for _ in range(la + 1)]
    for i in range(la + 1):
        d[i][0] = i
    for j in range(lb + 1):
        d[0][j] = j
    for i in range(1, la + 1):
        for j in range(1, lb + 1):
            cost = 0 if a[i - 1] == b[j - 1] else 1
            d[i][j] = min(d[i - 1][j] + 1, d[i][j - 1] + 1, d[i - 1][j - 1] + cost)
            if i > 1 and j > 1 and a[i - 1] == b[j - 2] and a[i - 2] == b[j - 1]:
                d[i][j] = min(d[i][j], d[i - 2][j - 2] + 1)
    return d[la][lb]


def normalize(text: str) -> str:
    """Lower-case and map hyphens/underscores to spaces, keeping character positions."""
    if text.isascii():
        return text.lower().replace("-", " ").replace("_", " ")
    out = []
    for ch in text:
        low = ch.lower()
        ch = low if len(low) == 1 else ch
        out.append(" " if ch in "-_" else ch)
    return "".join(out)


def _tokens(text: str):
    """Word tokens of a normalized string with their (start, end) character spans."""
    return [(m.group(0), m.start(), m.end()) for m in re.finditer(r"[^\W_]+", text)]


def _token_close(subject_token: str, query_token: str) -> bool:
    if subject_token == query_token:
        return True
    if len(subject_token) < 4:
        return False
    limit = 2 if len(subject_token) >= 6 else 1
    return _osa(subject_token, query_token) <= limit


def find_subject(query: str, subject: str):
    """Character span of the subject in the query, or None.

    An exact normalized match must sit on word boundaries; otherwise every subject token
    must align with a consecutive query token (approximate for tokens of >= 4 chars).
    """
    qn, sn = normalize(query), normalize(subject).strip()
    if not sn:
        return None
    for m in re.finditer(re.escape(sn), qn):
        before = qn[m.start() - 1] if m.start() > 0 else " "
        after = qn[m.end()] if m.end() < len(qn) else " "
        if not before.isalnum() and not after.isalnum():
            return m.start(), m.end()
    s_tokens = [t for t, _, _ in _tokens(sn)]
    q_tokens = _tokens(qn)
    m = len(s_tokens)
    if m == 0 or m > len(q_tokens):
        return None
    for start in range(len(q_tokens) - m + 1):
        window = q_tokens[start : start + m]
        if all(_token_close(s, q[0]) for s, q in zip(s_tokens, window)):
            return window[0][1], window[-1][2]
    return None


def clause_with_span(text: str, span) -> tuple[str, tuple[int, int]]:
    """The sentence of `text` containing `span`, and the span relative to it."""
    start, end = span
    left = 0
    for m in _SENTENCE_END.finditer(text, 0, start):
        left = m.end()
    m = _SENTENCE_END.search(text, end)
    right = m.end() if m else len(text)
    clause = text[left:right]
    lead = len(clause) - len(clause.lstrip())
    return clause.strip(), (start - left - lead, end - left - lead)


def relation_text(text: str, span) -> str:
    """The clause containing `span` with the subject replaced by the placeholder."""
    clause, (s, e) = clause_with_span(text, span)
    return (clause[:s] + PLACEHOLDER + clause[e:]).strip()


def key_text(prompt: str, subject: str) -> str:
    """Relation text of a stored prompt (the whole prompt if the subject is not found)."""
    span = find_subject(prompt, subject)
    return relation_text(prompt, span) if span else prompt


def usable_aliases(aliases) -> list[str]:
    """Aliases that can name a subject on their own.

    shortcut: a length and capitalisation test, which drops lower-case descriptions and
    two- and three-letter codes that match ordinary words; replace it if a store needs
    short names such as acronyms.
    """
    return [
        a for a in aliases if len(a) >= 4 and any(c.isupper() or c.isdigit() for c in a)
    ]


_PRONOUN = re.compile(
    r"\b(he|she|it|they|him|her|them|his|hers|its|their|theirs)\b", re.I
)
_TR_PRONOUN = re.compile(r"\b(onun|ona|onu|ondan|onda|kendisi|kendisinin|o)\b", re.I)
_POSSESSIVE = {"his", "hers", "its", "their", "theirs"}
# a capitalised word that does not open a sentence
_NAME = re.compile(r"(?<![.!?]\s)(?<!^)\b[A-Z][\w-]+")
_CAP_SPAN = re.compile(
    r"\b[A-ZÇĞİÖŞÜ][^\W_]*(?:[-][A-ZÇĞİÖŞÜ][^\W_]*)*(?:\s+[A-ZÇĞİÖŞÜ][^\W_]*(?:[-][A-ZÇĞİÖŞÜ][^\W_]*)*)*"
)
_SENTENCE_START_RE = re.compile(r"(?:^|[.!?]\s+)$")
_SENTENCE_STARTERS = frozenset(
    {
        "the",
        "a",
        "an",
        "what",
        "where",
        "who",
        "when",
        "which",
        "how",
        "why",
        "tell",
        "please",
        "describe",
        "explain",
        "name",
        "list",
        "give",
        "is",
        "are",
        "was",
        "were",
        "do",
        "does",
        "did",
        "can",
        "could",
        "in",
        "on",
        "at",
        "for",
        "to",
        "from",
        "by",
        "about",
        "he",
        "she",
        "it",
        "they",
        "we",
        "i",
        "you",
        "his",
        "her",
        "its",
        "their",
        "this",
        "that",
        "these",
        "those",
        "yes",
        "no",
        "bu",
        "şu",
        "o",
        "ne",
        "nerede",
        "neresi",
        "kim",
        "kimin",
        "hangi",
        "nasıl",
        "neden",
        "kaç",
        "lütfen",
        "bana",
        "onun",
        "ona",
        "onu",
        "onlar",
    }
)


def _extract_entities_independent(text: str) -> list[str]:
    """Extract capitalized entity spans without consulting any store state."""
    entities: list[str] = []
    for m in _CAP_SPAN.finditer(text):
        span = m.group(0)
        at_start = bool(_SENTENCE_START_RE.search(text[: m.start()]))
        words = span.split()
        if at_start:
            while words and words[0].lower() in _SENTENCE_STARTERS:
                words.pop(0)
        if not words:
            continue
        cleaned = " ".join(words)
        if cleaned not in entities:
            entities.append(cleaned)
    return entities


def resolve_reference_independent(query: str, history) -> str:
    """Store-independent pronoun resolution preserving Proposition 2 locality.

    Never reads the store or router. Substitutes a pronoun only when the most recent
    history turn mentioning any entity names exactly one unambiguous entity; if a turn
    names two or more entities (e.g., ``"Ann and Bob met in Paris."``), abstains and
    returns ``query`` unchanged regardless of which entries exist in the store.
    """
    if _extract_entities_independent(query):
        return query
    en_found = _PRONOUN.search(query)
    tr_found = None if en_found is not None else _TR_PRONOUN.search(query)
    found = en_found or tr_found
    if found is None:
        return query
    for turn in reversed(list(history)):
        entities = _extract_entities_independent(turn)
        if not entities:
            continue
        if len(entities) != 1:
            return query
        subject = entities[0]
        word = found.group(1).lower()
        if en_found is not None:
            following = query[found.end() :].lstrip()[:1]
            possessive = word in _POSSESSIVE or (word == "her" and following.isalnum())
            name = f"{subject}'s" if possessive else subject
        else:
            tr_suffix = {
                "onun": "'in",
                "kendisinin": "'in",
                "ona": "'a",
                "onu": "'ı",
                "ondan": "'dan",
                "onda": "'da",
            }.get(word, "")
            name = f"{subject}{tr_suffix}"
        return query[: found.start()] + name + query[found.end() :]
    return query


def _named_entries(text: str, router) -> list[int]:
    """Entries whose subject or alias `text` spells out; a near-spelling is not a mention.

    No relation check follows a rewrite's choice of subject, so the approximate match
    that route() can afford would turn the word "more" into the alias "Morven" here.
    """
    candidates, spans = router.candidates(text)
    tn = normalize(text)
    return [
        i
        for i, (start, end) in zip(candidates, spans)
        if tn[start:end] in router._by_subject
    ]


def _named_subjects(text: str, router) -> list[str]:
    if hasattr(router, "exact_named_subjects"):
        return router.exact_named_subjects(text)
    candidates = _named_entries(text, router)
    return [router.subjects[candidates[0]]] if candidates else []


def resolve_reference(query: str, history, router) -> str:
    """Replace the query's pronoun with the stored subject the conversation is about.

    The query is returned unchanged if it names a stored subject itself, has no pronoun,
    or if a more recent turn names someone the store does not hold: the pronoun then most
    likely refers to that name, and answering from the base model is the safe failure.

    shortcut: the last named entity wins and names are found by capitalisation, so
    this misreads questions about two entities at once; a coreference model would
    handle those.
    """
    if _named_subjects(query, router):
        return query
    found = _PRONOUN.search(query)
    if found is None:
        return query
    for turn in reversed(list(history)):
        subjects = _named_subjects(turn, router)
        if subjects:
            subject = subjects[0]
            word = found.group(1).lower()
            following = query[found.end() :].lstrip()[:1]
            possessive = word in _POSSESSIVE or (word == "her" and following.isalnum())
            name = f"{subject}'s" if possessive else subject
            return query[: found.start()] + name + query[found.end() :]
        if _NAME.search(turn):
            return query
    return query


class RouterV4:
    """Same interface as pilot.Router: route(q, enc) -> (index or None, similarity)."""

    def __init__(self, enc, facts, tau: float):
        self.tau = tau
        self.key_texts = [key_text(f["probe"], f["subject"]) for f in facts]
        self.keys = enc.encode(self.key_texts, normalize_embeddings=True)
        self._index(facts)

    def _index(self, facts):
        self.subjects = [f["subject"] for f in facts]
        self._by_subject: dict[str, list[int]] = {}
        for i, s in enumerate(self.subjects):
            self._by_subject.setdefault(normalize(s).strip(), []).append(i)
        for i, f in enumerate(facts):
            for alias in usable_aliases(f.get("aliases", ())):
                entries = self._by_subject.setdefault(normalize(alias).strip(), [])
                if i not in entries:
                    entries.append(i)
        # content order of the entries: ties between candidates are broken by it, so
        # routing depends on the stored set and not on the order of insertion
        self._content = [
            (
                normalize(f["subject"]).strip(),
                key_text(f["probe"], f["subject"]),
                str(f.get("id", "")),
            )
            for f in facts
        ]
        # token index: a subject can match only if each of its tokens is close to some
        # query token, so the full alignment runs on few subjects
        self._subject_tokens = {
            s: [t for t, _, _ in _tokens(s)] for s in self._by_subject
        }
        self._vocab = sorted({t for ts in self._subject_tokens.values() for t in ts})
        self._close_cache: dict[str, frozenset] = {}

    def _close(self, query_token: str) -> frozenset:
        if query_token not in self._close_cache:
            self._close_cache[query_token] = frozenset(
                t
                for t in self._vocab
                if abs(len(t) - len(query_token)) <= 2 and _token_close(t, query_token)
            )
        return self._close_cache[query_token]

    def _possible(self, q: str):
        qn = normalize(q)
        close = set()
        for t, _, _ in _tokens(qn):
            close |= self._close(t)
        return [
            s
            for s, ts in self._subject_tokens.items()
            if (ts and all(t in close for t in ts)) or (s and s in qn)
        ]

    def candidates(self, q: str):
        """(indices, spans) of the entries of the top-ranked matching subjects, or ([], []).

        Matching subjects are ranked by the length of the query text they match, then
        exact over approximate match, so a near-namesake (Roberta Smith) never displaces
        an exact match of the same words (Robert Smith), while a longer subject still wins
        over its prefix (Paris Hilton over Paris). Every entry of every subject tied at
        the top is a candidate, with the span of its own subject. Candidates are ordered by content (subject, key text, id), so ties, here
        and between equal similarities in route(), do not depend on insertion order.
        """
        qn = normalize(q)
        best, best_rank = [], None
        for subject in self._possible(q):
            span = find_subject(q, subject)
            if span is None:
                continue
            rank = (span[1] - span[0], qn[span[0] : span[1]] == subject)
            if best_rank is None or rank > best_rank:
                best, best_rank = [], rank
            if rank == best_rank:
                best += [(i, span) for i in self._by_subject[subject]]
        best.sort(key=lambda c: (self._content[c[0]], c[0]))
        return [i for i, _ in best], [s for _, s in best]

    def _query_vecs(self, q: str, spans, enc):
        """Relation-text embedding of the query for each candidate span."""
        texts = [relation_text(q, s) for s in spans]
        unique = sorted(set(texts))
        vecs = dict(zip(unique, enc.encode(unique, normalize_embeddings=True)))
        return [vecs[t] for t in texts]

    def score(self, q: str, enc):
        """All candidate similarities, for calibration: (indices, sims) or ([], [])."""
        cand, spans = self.candidates(q)
        if not cand:
            return [], []
        vs = self._query_vecs(q, spans, enc)
        return cand, [float(self.keys[i] @ v) for i, v in zip(cand, vs)]

    def route(self, q, enc):
        cand, sims = self.score(q, enc)
        if not cand:
            return None, 0.0
        k = max(range(len(cand)), key=lambda t: sims[t])
        j, sim = cand[k], sims[k]
        return (j if sim >= self.tau else None), sim


class RouterV5(RouterV4):
    """Router v4 plus a contrast test against the relation keys of all stored facts (SS72).

    The best candidate i is accepted only if s_i >= tau and s_i >= max_j cos(r(q), k_j) - m
    over every stored key j, whatever its subject: a query whose relation is stored for
    another subject is closer to that key than to the candidate's and is rejected.
    """

    def __init__(self, enc, facts, tau: float, margin: float):
        super().__init__(enc, facts, tau)
        self.margin = margin

    def contrast_score(self, q: str, enc):
        """(indices, sims, best similarity to any stored key) or ([], [], None)."""
        cand, spans = self.candidates(q)
        if not cand:
            return [], [], None
        vs = self._query_vecs(q, spans, enc)
        return (
            cand,
            [float(self.keys[i] @ v) for i, v in zip(cand, vs)],
            max(float((self.keys @ v).max()) for v in vs),
        )

    def route(self, q, enc):
        cand, sims, best = self.contrast_score(q, enc)
        if not cand:
            return None, 0.0
        k = max(range(len(cand)), key=lambda t: sims[t])
        j, sim = cand[k], sims[k]
        ok = sim >= self.tau and sim >= best - self.margin
        return (j if ok else None), sim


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


class CrossScorer:
    def __init__(self, model_id: str, device: str = "cuda", cache_maxsize: int = 16384):
        from sentence_transformers import CrossEncoder

        self.model = CrossEncoder(model_id, device=device)
        self._cache_maxsize = cache_maxsize
        self._cache: OrderedDict[tuple[str, str], float] = OrderedDict()

    def clear_cache(self) -> None:
        self._cache.clear()

    def prefetch_pairs(self, pairs, *, trim: bool = True):
        missing = sorted({p for p in pairs if p not in self._cache})
        if missing:
            scores = self.model.predict(
                missing, batch_size=128, show_progress_bar=False
            )
            for p, s in zip(missing, (float(x) for x in np.ravel(scores))):
                self._cache[p] = s
                self._cache.move_to_end(p)
            if trim:
                while len(self._cache) > self._cache_maxsize:
                    self._cache.popitem(last=False)

    def sims(self, query: str, keys: list[str]) -> list[float]:
        pairs = [(query, k) for k in keys]
        self.prefetch_pairs(pairs, trim=False)
        out = []
        for p in pairs:
            val = self._cache[p]
            self._cache.move_to_end(p)
            out.append(val)
        while len(self._cache) > self._cache_maxsize:
            self._cache.popitem(last=False)
        return out


class RouterV7(RouterV4):
    """route(q, enc=None) -> (index or None, score); `enc` is ignored."""

    def __init__(self, facts, scorer, tau: float, extra_keys=None, relation_tau=None):
        self.tau = tau
        self.scorer = scorer
        # SS107: per-relation thresholds, for entries that carry a relation identifier
        relation_tau = relation_tau or {}
        self.taus = [relation_tau.get(f.get("relation"), tau) for f in facts]
        self.key_sets = []
        for f in facts:
            keys = [key_text(f["probe"], f["subject"])]
            for p in (extra_keys or {}).get(f"{f['subject']}\t{f['probe']}", []):
                span = find_subject(p, f["subject"])
                if span is not None:
                    k = relation_text(p, span)
                    if k not in keys:
                        keys.append(k)
            self.key_sets.append(keys)
        self._index(facts)

    def score(self, q: str, enc=None):
        cand, spans = self.candidates(q)
        if not cand:
            return [], []
        return cand, [
            max(self.scorer.sims(relation_text(q, s), self.key_sets[i]))
            for i, s in zip(cand, spans)
        ]

    def route(self, q, enc=None):
        cand, sims = self.score(q)
        if not cand:
            return None, 0.0
        k = max(range(len(cand)), key=lambda t: sims[t])
        j, sim = cand[k], sims[k]
        return (j if sim >= self.taus[j] else None), sim


# SS138: per-relation thresholds for the default relation encoder at tau 0.7501. They need
# a "relation" on the entry; any other relation, or an entry without one, keeps tau.
RELATION_TAU = {"P103": 0.7835, "P30": 0.7968, "P37": 0.8281, "P495": 0.8128}

SCORERS = {
    "minilm": ("bi", "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2", ""),
    "mpnet": ("bi", "sentence-transformers/all-mpnet-base-v2", ""),
    "bge": ("bi", "BAAI/bge-large-en-v1.5", ""),
    "e5": ("bi", "intfloat/e5-large-v2", "query: "),
    "quora_ce": ("cross", "cross-encoder/quora-roberta-large", ""),
    # SS76: all-mpnet-base-v2 trained offline on relation triplets (train_relation_encoder.py)
    "relenc": ("bi", "results/live_learning/confirm/relation_encoder_mpnet", ""),
    # SS154: multilingual mpnet trained on SS76 triplets (repairs Turkish queries)
    "relenc-m": ("bi", "results/live_learning/confirm/relation_encoder_mmpnet", ""),
    # SS77: trained on Wikidata property templates (A: no CounterFact relation; B: + SS76)
    "wikiA": ("bi", "results/live_learning/confirm/relation_encoder_wiki_A", ""),
    "wikiB": ("bi", "results/live_learning/confirm/relation_encoder_wiki_B", ""),
}

DEFAULT_SCORER = "lang_split"


def make_scorer(name: str, device: str = "cuda"):
    if name == "lang_split":
        from relic.verifier import LangSplitScorer

        return LangSplitScorer(
            make_scorer("relenc", device=device),
            make_scorer("relenc-m", device=device),
        )
    kind, model_id, prefix = SCORERS[name]
    return (
        BiScorer(model_id, prefix, device)
        if kind == "bi"
        else CrossScorer(model_id, device)
    )


class RouterV10(RouterV7):
    """SS78: router v8 plus per-fact negative keys generated at write time.

    The best candidate is accepted only if s_pos >= tau and s_pos - s_neg >= margin, where
    s_neg is its maximum similarity to its own negative keys (no negatives: -inf).
    """

    def __init__(
        self, facts, scorer, tau: float, margin: float, neg_keys, extra_keys=None
    ):
        super().__init__(facts, scorer, tau, extra_keys)
        self.margin = margin
        self.neg_sets = []
        for f in facts:
            negs = []
            for p in neg_keys.get(f"{f['subject']}\t{f['probe']}", []):
                span = find_subject(p, f["subject"])
                if span is not None:
                    negs.append(relation_text(p, span))
            self.neg_sets.append(negs)

    def pos_neg(self, q: str):
        """(candidate index or None, s_pos, s_neg) for the best candidate by s_pos."""
        cand, spans = self.candidates(q)
        if not cand:
            return None, 0.0, float("-inf")
        texts = [relation_text(q, s) for s in spans]
        sims = [max(self.scorer.sims(r, self.key_sets[i])) for i, r in zip(cand, texts)]
        k = max(range(len(cand)), key=lambda t: sims[t])
        j, r = cand[k], texts[k]
        negs = self.neg_sets[j]
        s_neg = max(self.scorer.sims(r, negs)) if negs else float("-inf")
        return j, sims[k], s_neg

    def route(self, q, enc=None):
        j, s_pos, s_neg = self.pos_neg(q)
        if j is None:
            return None, 0.0
        ok = s_pos >= self.tau and s_pos - s_neg >= self.margin
        return (j if ok else None), s_pos


class TwoStageRouter:
    """Two-stage router: O(|q|) SubjectIndex retrieval + FactVerifier scoring."""

    def __init__(
        self,
        index: SubjectIndex,
        verifier: FactVerifier,
        tau: float,
        relation_tau: dict[str, float] | None = None,
        shortlist_scorer=None,
        shortlist_k: int = 8,
        use_rewrites: bool = False,
    ) -> None:
        if shortlist_k < 1:
            raise ValueError(f"shortlist_k must be >= 1, got {shortlist_k}")
        self.index = index
        self.verifier = verifier
        self.tau = tau
        self.relation_tau = dict(relation_tau or {})
        self.shortlist_scorer = shortlist_scorer
        self.shortlist_k = shortlist_k
        self.use_rewrites = use_rewrites

    def add(self, fid: str, entry: dict, phrasings=(), rewrites=()) -> None:
        """Add or replace an entry in the underlying SubjectIndex."""
        self.index.add(fid, entry, phrasings=phrasings, rewrites=rewrites)

    def remove(self, fid: str) -> None:
        """Remove an entry from the underlying SubjectIndex."""
        self.index.remove(fid)

    def update_phrasings(self, fid: str, phrasings) -> None:
        """Update duplicate-write phrasings for an active entry."""
        self.index.update_phrasings(fid, phrasings)

    def candidates(self, query: str) -> tuple[list[str], list[tuple[int, int]]]:
        """Return Stage-1 content-ordered candidate IDs and original query spans."""
        return self.index.candidates(query)

    def exact_named_subjects(self, text: str) -> list[str]:
        """Return subject strings for exact word-boundary subject/alias hits."""
        return [
            self.index.subject_of(fid) for fid in self.index.exact_named_entries(text)
        ]

    def _shortlist(
        self,
        query: str,
        fids: list[str],
        spans: list[tuple[int, int]],
    ) -> tuple[list[str], list[tuple[int, int]]]:
        if len(fids) <= self.shortlist_k or self.shortlist_scorer is None:
            return fids, spans
        rel_cache: dict[tuple[int, int], str] = {}
        scores: list[float] = []
        for fid, span in zip(fids, spans):
            q_rel = rel_cache.get(span)
            if q_rel is None:
                q_rel = relation_text(query, span)
                rel_cache[span] = q_rel
            keys = self.index.get_relation_keys(fid)
            scores.append(
                max(self.shortlist_scorer.sims(q_rel, keys)) if keys else float("-inf")
            )
        top_indices = sorted(
            range(len(fids)),
            key=lambda i: (-scores[i], i),
        )[: self.shortlist_k]
        top_indices.sort()
        return [fids[i] for i in top_indices], [spans[i] for i in top_indices]

    def _verifier_item(self, clause: str, fid: str) -> dict:
        return {
            "clause": clause,
            "entry": self.index.get_entry(fid),
            "phrasings": self.index.get_phrasings(fid),
            "rewrites": self.index.get_rewrites(fid) if self.use_rewrites else [],
        }

    def score(self, query: str) -> tuple[list[str], list[float]]:
        """Score Stage-1 (and shortlisted) candidates with the Stage-2 verifier."""
        fids, spans = self.candidates(query)
        if not fids:
            return [], []
        fids, spans = self._shortlist(query, fids, spans)
        clause_cache: dict[tuple[int, int], str] = {}
        items: list[dict] = []
        for fid, span in zip(fids, spans):
            clause = clause_cache.get(span)
            if clause is None:
                clause = clause_with_span(query, span)[0]
                clause_cache[span] = clause
            items.append(self._verifier_item(clause, fid))
        scores = [float(s) for s in self.verifier.score_batch(items)]
        return fids, scores

    def route(self, query: str) -> tuple[str | None, float]:
        """Route ``query`` to at most one stored entry ID, or return ``(None, score)``."""
        fids, scores = self.score(query)
        if not fids:
            return None, 0.0
        k = max(range(len(fids)), key=lambda i: scores[i])
        fid, best = fids[k], scores[k]
        threshold = self.relation_tau.get(
            self.index.get_entry(fid).get("relation"), self.tau
        )
        return (fid if best >= threshold else None), best

    def score_entry(
        self, query: str, fid: str, span: tuple[int, int] | None = None
    ) -> float:
        """Score one active entry against ``query`` (optionally scoped by ``span``)."""
        clause = clause_with_span(query, span)[0] if span is not None else query
        return float(self.verifier.score_batch([self._verifier_item(clause, fid)])[0])


_QUESTION_START_RE = re.compile(
    r"^\s*(?:what|who|whom|whose|where|when|which|how|why|in\s+which|on\s+which|at\s+which|from\s+which|to\s+which|is|are|was|were|do|does|did|can|could|name)\b",
    re.IGNORECASE,
)


def is_question_query(query: str) -> bool:
    """True when a query is phrased as a natural question rather than a cloze completion."""
    q = query.strip()
    return q.endswith("?") or bool(_QUESTION_START_RE.match(q))


class HybridTwoStageRouter(TwoStageRouter):
    """Zero-overfitting hybrid router fusing trained ``relenc`` with a frozen multilingual verifier.

    Dispatches by query language and surface form using the exact same O(|q|)
    ``SubjectIndex(morphology=True)`` Stage-1 index:
      - Turkish queries -> frozen multilingual verifier alone (``tau_tr``).
      - English natural questions -> fused ``w_q * relenc + (1 - w_q) * verifier``.
        The threshold is ``tau_q``. When ``question_relation_tau`` is given, a
        relation listed there overrides ``tau_q``; English questions never
        consult the cloze ``relation_tau``.
      - English cloze prompts -> fused ``w_cloze * relenc + (1 - w_cloze) * verifier``
        with ``relation_tau`` (preserving ``relenc``'s cloze precision with zero retraining).
    """

    def __init__(
        self,
        index,
        en_scorer,
        verifier,
        *,
        tau: float = 0.7501,
        tau_q: float = 0.78,
        tau_tr: float = 0.75,
        w_cloze: float = 0.85,
        w_q: float = 0.50,
        relation_tau: dict | None = None,
        question_relation_tau: dict | None = None,
        shortlist_scorer=None,
        shortlist_k: int = 8,
        use_rewrites: bool = False,
    ) -> None:
        super().__init__(
            index,
            verifier,
            tau=tau,
            relation_tau=relation_tau,
            shortlist_scorer=shortlist_scorer,
            shortlist_k=shortlist_k,
            use_rewrites=use_rewrites,
        )
        self.en_scorer = en_scorer
        self.tau_q = float(tau_q)
        self.tau_tr = float(tau_tr)
        self.w_cloze = float(w_cloze)
        self.w_q = float(w_q)
        self.question_relation_tau = (
            dict(question_relation_tau) if question_relation_tau is not None else None
        )

    def _query_mode(self, query: str) -> str:
        from relic.verifier import is_turkish_query

        if is_turkish_query(query):
            return "tr"
        if is_question_query(query):
            return "en_q"
        return "en_cloze"

    def _relenc_scores(
        self, query: str, fids: list[str], spans: list[tuple[int, int]]
    ) -> list[float]:
        out: list[float] = []
        for fid, span in zip(fids, spans):
            rel = relation_text(query, span)
            keys = self.index.get_relation_keys(fid)
            out.append(float(max(self.en_scorer.sims(rel, keys))) if keys else 0.0)
        return out

    def score(self, query: str) -> tuple[list[str], list[float]]:
        fids, spans = self.candidates(query)
        if not fids:
            return [], []
        fids, spans = self._shortlist(query, fids, spans)
        mode = self._query_mode(query)

        clause_cache: dict[tuple[int, int], str] = {}
        items: list[dict] = []
        for fid, span in zip(fids, spans):
            clause = clause_cache.get(span)
            if clause is None:
                clause = clause_with_span(query, span)[0]
                clause_cache[span] = clause
            items.append(self._verifier_item(clause, fid))

        v_scores = [float(s) for s in self.verifier.score_batch(items)]
        if mode == "tr":
            return fids, v_scores

        r_scores = self._relenc_scores(query, fids, spans)
        w = self.w_q if mode == "en_q" else self.w_cloze
        fused = [w * r + (1.0 - w) * v for r, v in zip(r_scores, v_scores)]
        return fids, fused

    def route(self, query: str) -> tuple[str | None, float]:
        fids, scores = self.score(query)
        if not fids:
            return None, 0.0
        k = max(range(len(fids)), key=lambda i: scores[i])
        fid, best = fids[k], scores[k]
        mode = self._query_mode(query)
        if mode == "tr":
            threshold = self.tau_tr
        elif mode == "en_q":
            # Cloze relation_tau is not an English-question threshold.
            q_tau = self.question_relation_tau
            if q_tau is None:
                threshold = self.tau_q
            else:
                threshold = q_tau.get(
                    self.index.get_entry(fid).get("relation"), self.tau_q
                )
        else:
            threshold = self.relation_tau.get(
                self.index.get_entry(fid).get("relation"), self.tau
            )
        return (fid if best >= threshold else None), best

    def score_entry(
        self, query: str, fid: str, span: tuple[int, int] | None = None
    ) -> float:
        mode = self._query_mode(query)
        if span is None:
            span = find_subject(query, self.index.get_entry(fid)["subject"])
        v = super().score_entry(query, fid, span)
        if mode == "tr":
            return v
        rel = relation_text(query, span) if span is not None else query
        keys = self.index.get_relation_keys(fid)
        r = float(max(self.en_scorer.sims(rel, keys))) if keys else 0.0
        w = self.w_q if mode == "en_q" else self.w_cloze
        return w * r + (1.0 - w) * v


import sys as _sys  # noqa: E402

_index_mod = _sys.modules.get("relic.router_index")
if _index_mod is None or hasattr(_index_mod, "SubjectIndex"):
    from relic.router_index import SubjectIndex, normalize_v2  # noqa: E402, F401

from relic.verifier import (  # noqa: E402, F401
    FactVerifier,
    LangSplitScorer,
    NliVerifier,
    QwenRerankerVerifier,
    RerankerVerifier,
    make_verifier,
)


def __getattr__(name: str):
    if name in ("SubjectIndex", "normalize_v2"):
        from relic import router_index

        val = getattr(router_index, name)
        globals()[name] = val
        return val
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
