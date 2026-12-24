"""Stage-1 normalization, Turkish morphology, and incremental SubjectIndex."""

from __future__ import annotations

import re
from collections.abc import Sequence

from relic.router import _osa, _token_close, key_text, usable_aliases

_TOKEN_RE = re.compile(r"[^\W_]+")

# Deterministic Turkish nominal inflectional suffixes (normalized with ı -> i,
# lengths 1..6), sorted longest-first for deterministic longest-match stripping.
_RAW_TURKISH_SUFFIXES = (
    # Plural + case / possessive (3..6)
    "lardan",
    "lerden",
    "larina",
    "lerine",
    "larini",
    "lerini",
    "larda",
    "lerde",
    "larin",
    "lerin",
    "larla",
    "lerle",
    "lara",
    "lere",
    "lari",
    "leri",
    "lar",
    "ler",
    # 3sg possessive + case (4..6)
    "sindan",
    "sinden",
    "sundan",
    "sünden",
    "sinda",
    "sinde",
    "sunda",
    "sünde",
    "sinin",
    "sunun",
    "sünün",
    "sina",
    "sine",
    "sini",
    "suna",
    "sunu",
    "süne",
    "sünü",
    # Locative + -ki forms (4..6)
    "dakini",
    "dekini",
    "takini",
    "tekini",
    "ndaki",
    "ndeki",
    "daki",
    "deki",
    "taki",
    "teki",
    # Copula / predicative + plural (3..6)
    "dirlar",
    "dirler",
    "durlar",
    "dürler",
    "tirlar",
    "tirler",
    "turlar",
    "türler",
    "dir",
    "dur",
    "dür",
    "tir",
    "tur",
    "tür",
    # Ablative / locative / genitive / buffer-n forms (2..4)
    "ndan",
    "nden",
    "dan",
    "den",
    "tan",
    "ten",
    "nin",
    "nun",
    "nün",
    "nda",
    "nde",
    "da",
    "de",
    "ta",
    "te",
    "in",
    "un",
    "ün",
    "na",
    "ne",
    "ni",
    "nu",
    "nü",
    # Post-vowel / instrumental / 3sg bare (2..3)
    "yla",
    "yle",
    "ya",
    "ye",
    "yi",
    "yu",
    "yü",
    "la",
    "le",
    "si",
    "su",
    "sü",
    # Bare dative / accusative (1)
    "a",
    "e",
    "i",
    "u",
    "ü",
)

TURKISH_SUFFIXES: tuple[str, ...] = tuple(
    sorted(set(_RAW_TURKISH_SUFFIXES), key=lambda s: (-len(s), s))
)


def normalize_with_map(text: str) -> tuple[str, list[int]]:
    """Normalize text with Turkish İ/ı/I -> i folding and return a norm-to-orig map.

    The returned ``norm_to_orig`` list has length ``len(norm) + 1`` where
    ``norm_to_orig[i]`` is the starting character offset in ``text`` and
    ``norm_to_orig[-1] == len(text)``.
    """
    if text.isascii():
        norm = text.lower().replace("-", " ").replace("_", " ")
        return norm, list(range(len(text) + 1))

    out: list[str] = []
    cmap: list[int] = []
    prev_ch = ""
    for idx, ch in enumerate(text):
        if ch == "\u0307" and prev_ch in ("i", "I"):
            prev_ch = ch
            continue
        if ch in ("İ", "ı", "I"):
            mapped = "i"
        elif ch in ("-", "_"):
            mapped = " "
        else:
            low = ch.lower()
            mapped = low if len(low) == 1 else ch
        out.append(mapped)
        cmap.append(idx)
        prev_ch = ch
    cmap.append(len(text))
    return "".join(out), cmap


def normalize_v2(text: str) -> str:
    """Lower-case with Turkish İ/ı/I -> i folding and hyphen/underscore -> space."""
    if text.isascii():
        return text.lower().replace("-", " ").replace("_", " ")
    return normalize_with_map(text)[0]


_VOWEL_START = frozenset("aeiuü")
_SOFT_TO_HARD = {"b": "p", "c": "ç", "d": "t", "ğ": "k"}


def usable_short_acronyms(aliases) -> list[str]:
    """2-3 char all-uppercase alphanumeric acronyms matched case-sensitively."""
    return [a for a in aliases if 2 <= len(a) <= 3 and a.isupper() and a.isalnum()]


def strip_turkish_suffix(token: str) -> list[str]:
    """Return deduplicated candidate stems (len >= 4) after stripping a Turkish suffix.

    For vowel-initial suffixes, also reverses Turkish final-consonant softening
    (``ğ -> k`` for len >= 4; ``b/c/d -> p/ç/t`` for len >= 5 to avoid short
    English word collisions such as ``trade`` -> ``trat``).
    """
    if len(token) < 5:
        return []
    stems: list[str] = []
    seen: set[str] = set()
    for suf in TURKISH_SUFFIXES:
        if len(token) - len(suf) < 4:
            continue
        if token.endswith(suf):
            stem = token[: -len(suf)]
            if stem not in seen:
                seen.add(stem)
                stems.append(stem)
            if suf[0] in _VOWEL_START:
                last = stem[-1]
                hard = _SOFT_TO_HARD.get(last)
                if hard is not None and (last == "ğ" or len(stem) >= 5):
                    hardened = stem[:-1] + hard
                    if hardened not in seen:
                        seen.add(hardened)
                        stems.append(hardened)
    return stems


def _deletes_1(word: str) -> set[str]:
    return {word[:i] + word[i + 1 :] for i in range(len(word))}


def _deletes_2(d1: set[str]) -> set[str]:
    out: set[str] = set()
    for w in d1:
        for i in range(len(w)):
            out.add(w[:i] + w[i + 1 :])
    return out


def _subject_deletes(token: str, prefix_len: int) -> set[str]:
    """Delete variants indexed in SymSpell for a stored token (len >= 4)."""
    if len(token) < 4:
        return set()
    prefix = token[:prefix_len]
    d1 = _deletes_1(prefix)
    if len(token) >= 6:
        return d1 | _deletes_2(d1)
    return d1


def _query_delete_keys(token: str, prefix_len: int) -> set[str]:
    """Lookup keys in ``_delete_index`` for a query token (len >= 3)."""
    if len(token) < 3:
        return set()
    prefix = token[:prefix_len]
    keys = {prefix}
    if len(token) >= 4:
        d1 = _deletes_1(prefix)
        keys |= d1
        if len(token) >= 6:
            keys |= _deletes_2(d1)
    return keys


def _char_mask(word: str) -> int:
    """64-bit character presence mask for O(1) edit-distance lower-bound checks."""
    mask = 0
    for ch in word:
        mask |= 1 << (ord(ch) & 63)
    return mask


def _fast_token_close(s_tok: str, q_tok: str, s_mask: int, q_mask: int) -> bool:
    """Exact `_token_close` check with O(1) bitmask reject and prefix/suffix trim."""
    ls, lq = len(s_tok), len(q_tok)
    if ls < 4:
        return s_tok == q_tok
    limit = 2 if ls >= 6 else 1
    if abs(ls - lq) > limit:
        return False
    if (s_mask & ~q_mask).bit_count() > limit or (q_mask & ~s_mask).bit_count() > limit:
        return False
    i = 0
    while i < ls and i < lq and s_tok[i] == q_tok[i]:
        i += 1
    while ls > i and lq > i and s_tok[ls - 1] == q_tok[lq - 1]:
        ls -= 1
        lq -= 1
    rem_s, rem_q = ls - i, lq - i
    if rem_s <= limit and rem_q <= limit:
        return True
    if i == 0 and ls == len(s_tok) and lq == len(q_tok):
        return _token_close(s_tok, q_tok)
    return _osa(s_tok[i:ls], q_tok[i:lq]) <= limit


def _exact_word_span(qn: str, sn: str) -> tuple[int, int] | None:
    """First normalized span where ``sn`` matches ``qn`` on non-alnum boundaries."""
    n_q = len(qn)
    n_s = len(sn)
    pos = 0
    while True:
        idx = qn.find(sn, pos)
        if idx < 0:
            return None
        end = idx + n_s
        before = qn[idx - 1] if idx > 0 else " "
        after = qn[end] if end < n_q else " "
        if not before.isalnum() and not after.isalnum():
            return idx, end
        pos = end


class SubjectIndex:
    """Incremental O(|q|) Stage-1 entity index with Turkish morphology & SymSpell."""

    def __init__(
        self,
        morphology: bool = True,
        prefix_len: int = 7,
        short_acronyms: bool | None = None,
    ) -> None:
        self.morphology = morphology
        self.prefix_len = prefix_len
        self.short_acronyms = morphology if short_acronyms is None else short_acronyms
        self._entries: dict[str, dict] = {}
        self._phrasings: dict[str, list[str]] = {}
        self._rewrites: dict[str, list[str]] = {}
        self._relation_keys: dict[str, list[str]] = {}
        self._content: dict[str, tuple[str, str, str]] = {}
        self._by_subject: dict[str, set[str]] = {}
        self._entry_subjects: dict[str, set[str]] = {}
        self._short_acronyms: dict[str, set[str]] = {}
        self._entry_acronyms: dict[str, set[str]] = {}
        self._subject_tokens: dict[str, list[str]] = {}
        self._token_to_subjects: dict[str, set[str]] = {}
        self._token_refcount: dict[str, int] = {}
        self._token_mask: dict[str, int] = {}
        self._delete_index: dict[str, set[str]] = {}
        self._single_by_token: dict[str, set[str]] = {}
        self._pair_to_subjects: dict[tuple[str, str], set[str]] = {}
        self._empty_token_subjects: set[str] = set()

    def __len__(self) -> int:
        return len(self._entries)

    def get_entry(self, fid: str) -> dict:
        return self._entries[fid]

    def get_phrasings(self, fid: str) -> list[str]:
        return list(self._phrasings[fid])

    def get_rewrites(self, fid: str) -> list[str]:
        return list(self._rewrites[fid])

    def get_relation_keys(self, fid: str) -> list[str]:
        """Precomputed deduplicated relation keys for Stage-1 hub shortlisting."""
        return list(self._relation_keys.get(fid, ()))

    def _compute_relation_keys(self, fid: str) -> list[str]:
        entry = self._entries[fid]
        subject = entry["subject"]
        raw_keys = [
            entry.get("probe", ""),
            *self._phrasings[fid],
            *self._rewrites[fid],
        ]
        keys: list[str] = []
        seen: set[str] = set()
        for text in raw_keys:
            if not text:
                continue
            k = key_text(text, subject)
            if k not in seen:
                seen.add(k)
                keys.append(k)
        return keys

    def subject_of(self, fid: str) -> str:
        return self._entries[fid]["subject"]

    def _index_subject(self, sn: str) -> None:
        tokens = _TOKEN_RE.findall(sn)
        self._subject_tokens[sn] = tokens
        if not tokens:
            self._empty_token_subjects.add(sn)
            return
        if len(tokens) == 1:
            self._single_by_token.setdefault(tokens[0], set()).add(sn)
        else:
            self._pair_to_subjects.setdefault((tokens[0], tokens[1]), set()).add(sn)
        for tok in set(tokens):
            self._token_to_subjects.setdefault(tok, set()).add(sn)
            rc = self._token_refcount.get(tok, 0) + 1
            self._token_refcount[tok] = rc
            if rc == 1:
                self._token_mask[tok] = _char_mask(tok)
                for dkey in _subject_deletes(tok, self.prefix_len):
                    self._delete_index.setdefault(dkey, set()).add(tok)

    def _unindex_subject(self, sn: str) -> None:
        tokens = self._subject_tokens.pop(sn)
        if not tokens:
            self._empty_token_subjects.discard(sn)
            return
        if len(tokens) == 1:
            bucket = self._single_by_token.get(tokens[0])
            if bucket is not None:
                bucket.discard(sn)
                if not bucket:
                    del self._single_by_token[tokens[0]]
        else:
            pair = (tokens[0], tokens[1])
            bucket = self._pair_to_subjects.get(pair)
            if bucket is not None:
                bucket.discard(sn)
                if not bucket:
                    del self._pair_to_subjects[pair]
        for tok in set(tokens):
            subj_set = self._token_to_subjects.get(tok)
            if subj_set is not None:
                subj_set.discard(sn)
                if not subj_set:
                    del self._token_to_subjects[tok]
            rc = self._token_refcount.get(tok, 0) - 1
            if rc <= 0:
                self._token_refcount.pop(tok, None)
                self._token_mask.pop(tok, None)
                for dkey in _subject_deletes(tok, self.prefix_len):
                    dbucket = self._delete_index.get(dkey)
                    if dbucket is not None:
                        dbucket.discard(tok)
                        if not dbucket:
                            del self._delete_index[dkey]
            else:
                self._token_refcount[tok] = rc

    def add(
        self,
        fid: str,
        entry: dict,
        phrasings: Sequence[str] = (),
        rewrites: Sequence[str] = (),
    ) -> None:
        """Insert or replace ``fid`` and update token/SymSpell indices incrementally."""
        if fid in self._entries:
            self.remove(fid)
        subject = entry["subject"]
        probe = entry.get("probe", "")
        norm_subj = normalize_v2(subject).strip()
        kt = key_text(probe, subject) if probe else ""
        self._entries[fid] = entry
        self._phrasings[fid] = list(phrasings)
        self._rewrites[fid] = list(rewrites)
        self._relation_keys[fid] = self._compute_relation_keys(fid)
        self._content[fid] = (norm_subj, kt, fid)

        raw_subj = subject.strip()
        is_short_upper_subj = bool(
            self.short_acronyms and usable_short_acronyms((raw_subj,))
        )
        subj_names: set[str] = set()
        if norm_subj and not is_short_upper_subj:
            subj_names.add(norm_subj)
        for alias in usable_aliases(entry.get("aliases", ())):
            norm_alias = normalize_v2(alias).strip()
            if norm_alias:
                subj_names.add(norm_alias)
        self._entry_subjects[fid] = subj_names

        for sn in subj_names:
            fids = self._by_subject.get(sn)
            if fids is None:
                self._by_subject[sn] = {fid}
                self._index_subject(sn)
            else:
                fids.add(fid)

        acronyms: set[str] = set()
        if self.short_acronyms:
            if is_short_upper_subj:
                acronyms.add(raw_subj)
                self._short_acronyms.setdefault(raw_subj, set()).add(fid)
            for acr in usable_short_acronyms(entry.get("aliases", ())):
                acronyms.add(acr)
                self._short_acronyms.setdefault(acr, set()).add(fid)
        self._entry_acronyms[fid] = acronyms

    def remove(self, fid: str) -> None:
        """Remove ``fid`` and purge zero-refcount subjects, tokens, and delete keys."""
        if fid not in self._entries:
            raise KeyError(fid)
        del self._entries[fid]
        del self._phrasings[fid]
        del self._rewrites[fid]
        del self._relation_keys[fid]
        del self._content[fid]
        subj_names = self._entry_subjects.pop(fid)
        for sn in subj_names:
            fids = self._by_subject.get(sn)
            if fids is not None:
                fids.discard(fid)
                if not fids:
                    del self._by_subject[sn]
                    self._unindex_subject(sn)
        for acr in self._entry_acronyms.pop(fid, ()):
            afids = self._short_acronyms.get(acr)
            if afids is not None:
                afids.discard(fid)
                if not afids:
                    del self._short_acronyms[acr]

    def update_phrasings(self, fid: str, phrasings: Sequence[str]) -> None:
        """Replace stored duplicate-write phrasings for ``fid`` in O(1)."""
        if fid not in self._entries:
            raise KeyError(fid)
        self._phrasings[fid] = list(phrasings)
        self._relation_keys[fid] = self._compute_relation_keys(fid)

    def entries_for_exact_subject(self, subject: str) -> list[str]:
        """Content-ordered entry IDs matching ``normalize_v2(subject).strip()``."""
        sn = normalize_v2(subject).strip()
        fids = set(self._by_subject.get(sn, ()))
        if self.short_acronyms:
            raw = subject.strip()
            if raw in self._short_acronyms:
                fids |= self._short_acronyms[raw]
        if not fids:
            return []
        return sorted(fids, key=lambda fid: (self._content[fid], fid))

    def _match_query_token(
        self, q_tok: str
    ) -> tuple[bool, set[str], set[str], set[str]]:
        """Return ``(exact_present, suffix_stems, fuzzy_tokens, all_matched)``."""
        exact = q_tok in self._token_to_subjects
        suffix_stems: set[str] = set()
        if self.morphology and len(q_tok) >= 5:
            for stem in strip_turkish_suffix(q_tok):
                if stem in self._token_to_subjects:
                    suffix_stems.add(stem)

        fuzzy: set[str] = set()
        if len(q_tok) >= 3 and self._delete_index:
            q_mask = _char_mask(q_tok)
            checked: set[str] = set()
            token_mask = self._token_mask
            for dkey in _query_delete_keys(q_tok, self.prefix_len):
                bucket = self._delete_index.get(dkey)
                if not bucket:
                    continue
                for s_tok in bucket:
                    if s_tok == q_tok or s_tok in checked:
                        continue
                    checked.add(s_tok)
                    if _fast_token_close(s_tok, q_tok, token_mask[s_tok], q_mask):
                        fuzzy.add(s_tok)

        all_toks = set(suffix_stems) | fuzzy
        if exact:
            all_toks.add(q_tok)
        return exact, suffix_stems, fuzzy, all_toks

    def _collect_candidates(
        self,
        q_tokens: list[tuple[str, int, int]],
        pos_all: list[set[str]],
    ) -> set[str]:
        candidates: set[str] = set(self._empty_token_subjects)
        n_q = len(q_tokens)
        for pos in range(n_q):
            toks_here = pos_all[pos]
            if not toks_here:
                continue
            for tok in toks_here:
                sb = self._single_by_token.get(tok)
                if sb:
                    candidates |= sb
            if pos + 1 >= n_q:
                continue
            toks_next = pos_all[pos + 1]
            if not toks_next:
                continue
            left_cost = sum(len(self._token_to_subjects[a]) for a in toks_here)
            right_cost = sum(len(self._token_to_subjects[b]) for b in toks_next)
            if len(toks_here) * len(toks_next) <= max(min(left_cost, right_cost), 64):
                for a in toks_here:
                    for b in toks_next:
                        pb = self._pair_to_subjects.get((a, b))
                        if pb:
                            candidates |= pb
            else:
                if left_cost <= right_cost:
                    for tok in toks_here:
                        for sn in self._token_to_subjects[tok]:
                            ts = self._subject_tokens[sn]
                            if len(ts) >= 2 and ts[0] == tok and ts[1] in toks_next:
                                candidates.add(sn)
                else:
                    for tok in toks_next:
                        for sn in self._token_to_subjects[tok]:
                            ts = self._subject_tokens[sn]
                            if len(ts) >= 2 and ts[1] == tok and ts[0] in toks_here:
                                candidates.add(sn)
        return candidates

    def _align_subject_tokens(
        self,
        s_tokens: list[str],
        q_tokens: list[tuple[str, int, int]],
        pos_matches: list[tuple[bool, set[str], set[str], set[str]]],
    ) -> tuple[tuple[int, int], tuple[int, int]] | None:
        m_len = len(s_tokens)
        n_q = len(q_tokens)
        if m_len == 0 or m_len > n_q:
            return None

        best_span: tuple[int, int] | None = None
        best_rank: tuple[int, int] | None = None
        s_last = s_tokens[-1]

        for start_idx in range(n_q - m_len + 1):
            all_nonfinal_exact = True
            matched = True
            for offset in range(m_len - 1):
                sk = s_tokens[offset]
                q_tok = q_tokens[start_idx + offset][0]
                if sk == q_tok:
                    continue
                if sk in pos_matches[start_idx + offset][2]:
                    all_nonfinal_exact = False
                else:
                    matched = False
                    break
            if not matched:
                continue

            last_pos = start_idx + m_len - 1
            q_last, q_last_s, q_last_e = q_tokens[last_pos]
            _, suffix_stems, fuzzy_toks, _ = pos_matches[last_pos]

            if s_last == q_last:
                end_norm = q_last_e
                tier = 0
            elif self.morphology and s_last in suffix_stems:
                end_norm = q_last_s + len(s_last)
                tier = 1 if all_nonfinal_exact else 0
            elif s_last in fuzzy_toks:
                end_norm = q_last_e
                tier = 0
            else:
                continue

            start_norm = q_tokens[start_idx][1]
            rank = (end_norm - start_norm, tier)
            if best_rank is None or rank > best_rank:
                best_rank = rank
                best_span = (start_norm, end_norm)

        if best_rank is None or best_span is None:
            return None
        return best_rank, best_span

    def _candidates_with_tier(
        self, query: str
    ) -> tuple[list[str], list[tuple[int, int]], int | None]:
        qn, cmap = normalize_with_map(query)
        q_tokens = [(m.group(0), m.start(), m.end()) for m in _TOKEN_RE.finditer(qn)]
        if not q_tokens and not self._empty_token_subjects:
            return [], [], None

        tok_cache: dict[str, tuple[bool, set[str], set[str], set[str]]] = {}
        pos_matches: list[tuple[bool, set[str], set[str], set[str]]] = []
        pos_all: list[set[str]] = []
        for q_tok, _, _ in q_tokens:
            cached = tok_cache.get(q_tok)
            if cached is None:
                cached = self._match_query_token(q_tok)
                tok_cache[q_tok] = cached
            pos_matches.append(cached)
            pos_all.append(cached[3])

        cand_subjects = self._collect_candidates(q_tokens, pos_all)
        best: list[tuple[str, tuple[int, int]]] = []
        best_rank: tuple[int, int] | None = None

        for sn in cand_subjects:
            exact_span = _exact_word_span(qn, sn)
            if exact_span is not None:
                norm_span = exact_span
                rank = (exact_span[1] - exact_span[0], 2)
            else:
                aligned = self._align_subject_tokens(
                    self._subject_tokens[sn], q_tokens, pos_matches
                )
                if aligned is None:
                    continue
                rank, norm_span = aligned

            if best_rank is None or rank > best_rank:
                best = []
                best_rank = rank
            if rank == best_rank:
                orig_span = (cmap[norm_span[0]], cmap[norm_span[1]])
                for fid in self._by_subject[sn]:
                    best.append((fid, orig_span))

        if self._short_acronyms:
            seen_acr: set[str] = set()
            for m in _TOKEN_RE.finditer(query):
                raw_tok = m.group(0)
                if raw_tok in seen_acr or raw_tok not in self._short_acronyms:
                    continue
                seen_acr.add(raw_tok)
                orig_span = (m.start(), m.end())
                rank = (orig_span[1] - orig_span[0], 2)
                if best_rank is None or rank > best_rank:
                    best = []
                    best_rank = rank
                if rank == best_rank:
                    for fid in self._short_acronyms[raw_tok]:
                        best.append((fid, orig_span))

        if not best:
            return [], [], None

        # Deduplicate in case a short acronym and a normalized subject map to the same (fid, span)
        deduped = list(dict.fromkeys(best))
        deduped.sort(key=lambda item: (self._content[item[0]], item[0], item[1]))
        return (
            [fid for fid, _ in deduped],
            [span for _, span in deduped],
            best_rank[1] if best_rank is not None else None,
        )

    def candidates(self, query: str) -> tuple[list[str], list[tuple[int, int]]]:
        """Return content-ordered ``(fids, orig_spans)`` for top-ranked subjects."""
        fids, spans, _ = self._candidates_with_tier(query)
        return fids, spans

    def exact_named_entries(self, text: str) -> list[str]:
        """Content-ordered ``fids`` matching ``text`` on exact word boundaries."""
        fids, _, tier = self._candidates_with_tier(text)
        return fids if tier == 2 else []
