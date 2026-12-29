"""Names in a text: where a subject stands, and whom a pronoun means."""

from __future__ import annotations

import re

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


def one_word_apart(a: str, b: str) -> bool:
    """Whether two names are the same, or as long as each other and equal but for one word
    ("Airbus A310" and "Airbus A320"). Those are the names a key confuses most."""
    x, y = ([t for t, _, _ in _tokens(normalize(n))] for n in (a, b))
    if x == y:
        return True
    return len(x) == len(y) > 1 and sum(s != t for s, t in zip(x, y)) == 1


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


def entities_in(text: str) -> list[str]:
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


def resolve_reference(query: str, history) -> str:
    """Store-independent pronoun resolution preserving Proposition 2 locality.

    Never reads the store or router. Substitutes a pronoun only when the most recent
    history turn mentioning any entity names exactly one unambiguous entity; if a turn
    names two or more entities (e.g., ``"Ann and Bob met in Paris."``), abstains and
    returns ``query`` unchanged regardless of which entries exist in the store.
    """
    if entities_in(query):
        return query
    en_found = _PRONOUN.search(query)
    tr_found = None if en_found is not None else _TR_PRONOUN.search(query)
    found = en_found or tr_found
    if found is None:
        return query
    for turn in reversed(list(history)):
        entities = entities_in(turn)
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
