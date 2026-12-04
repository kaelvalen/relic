"""Tests for Stage-1 normalization, Turkish morphology, and incremental SubjectIndex."""

from __future__ import annotations

import random
import statistics
import time

import numpy as np
import pytest

from relic.router import RouterV4, clause_with_span
from relic.router_index import (
    TURKISH_SUFFIXES,
    SubjectIndex,
    normalize_v2,
    normalize_with_map,
    strip_turkish_suffix,
)


class _StubEncoder:
    """Deterministic zero-cost encoder stub for RouterV4 parity construction."""

    def encode(self, texts, normalize_embeddings=True):
        return np.zeros((len(texts), 4), dtype=np.float32)


def _fact(fid: str, subject: str, probe: str | None = None, **extra) -> dict:
    probe_text = probe or f"The attribute of {subject} is"
    return {
        "id": fid,
        "subject": subject,
        "probe": probe_text,
        "answer": "value",
        "teach": f"{probe_text} value",
        **extra,
    }


def test_normalize_v2_folds_turkish_dotted_and_dotless_i():
    assert normalize_v2("İstanbul") == "istanbul"
    assert normalize_v2("Irak") == "irak"
    assert normalize_v2("İstanbul-Irak") == "istanbul irak"
    assert normalize_v2("Diyarbakır") == "diyarbakir"
    assert normalize_v2("Işıklı-Köy") == "işikli köy"
    assert normalize_v2("Çankırı_Ğüzel_Öşü") == "çankiri ğüzel öşü"

    norm, cmap = normalize_with_map("I\u0307stanbul-Irak")
    assert norm == "istanbul irak"
    assert len(cmap) == len(norm) + 1
    assert cmap[-1] == len("I\u0307stanbul-Irak")


def test_nfd_decomposed_turkish_span_maps_to_original_query():
    idx = SubjectIndex()
    idx.add("f1", _fact("f1", "İstanbul"))

    q = "I\u0307stanbul'da hava guzel. Ankara uzakta."
    fids, spans = idx.candidates(q)
    assert fids == ["f1"]
    assert spans == [(0, 9)]
    assert q[spans[0][0] : spans[0][1]] == "I\u0307stanbul"

    clause, (cs, ce) = clause_with_span(q, spans[0])
    assert clause == "I\u0307stanbul'da hava guzel."
    assert clause[cs:ce] == "I\u0307stanbul"


def test_turkish_apostrophe_and_unapostrophed_suffixes():
    assert len(TURKISH_SUFFIXES) > 0
    assert all(1 <= len(s) <= 6 for s in TURKISH_SUFFIXES)
    assert "almanya" in strip_turkish_suffix("almanyanin")
    assert "ali" not in strip_turkish_suffix("aliye")
    assert strip_turkish_suffix("alia") == []
    assert strip_turkish_suffix("alixyz") == []

    idx = SubjectIndex()
    idx.add("f_paris", _fact("f_paris", "Paris"))
    idx.add("f_dar", _fact("f_dar", "Darrieux"))
    idx.add("f_ist", _fact("f_ist", "İstanbul"))
    idx.add("f_alm", _fact("f_alm", "Almanya"))

    cases = [
        ("Paris'te ne var?", "f_paris", "Paris"),
        ("Darrieux'nün anadili nedir?", "f_dar", "Darrieux"),
        ("İstanbulda yaşayanlar", "f_ist", "İstanbul"),
        ("Almanyanın başkenti", "f_alm", "Almanya"),
    ]
    for query, want_fid, want_substr in cases:
        fids, spans = idx.candidates(query)
        assert fids == [want_fid], query
        assert len(spans) == 1
        assert query[spans[0][0] : spans[0][1]] == want_substr


def test_multiword_turkish_subject_with_suffix_and_clause_scoping():
    idx = SubjectIndex()
    idx.add("f_eu", _fact("f_eu", "Avrupa Birliği"))
    idx.add("f_ist", _fact("f_ist", "İstanbul"))

    q1 = "Avrupa Birliği'nin başkenti nedir? Diğer cümle."
    fids1, spans1 = idx.candidates(q1)
    assert fids1 == ["f_eu"]
    assert q1[spans1[0][0] : spans1[0][1]] == "Avrupa Birliği"
    clause1, _ = clause_with_span(q1, spans1[0])
    assert clause1 == "Avrupa Birliği'nin başkenti nedir?"

    q2 = "İstanbul'da, hava güzel."
    fids2, spans2 = idx.candidates(q2)
    assert fids2 == ["f_ist"]
    assert q2[spans2[0][0] : spans2[0][1]] == "İstanbul"
    clause2, _ = clause_with_span(q2, spans2[0])
    assert clause2 == "İstanbul'da, hava güzel."

    q3 = "Avrupa Birliğinin başkenti nedir? Diğer cümle."
    fids3, spans3 = idx.candidates(q3)
    assert fids3 == ["f_eu"]
    assert q3[spans3[0][0] : spans3[0][1]] == "Avrupa Birliği"
    clause3, _ = clause_with_span(q3, spans3[0])
    assert clause3 == "Avrupa Birliğinin başkenti nedir?"


def test_english_anti_prefix_guards():
    idx = SubjectIndex()
    idx.add("f_rome", _fact("f_rome", "Rome"))
    idx.add("f_iran", _fact("f_iran", "Iran"))
    idx.add("f_paris_hilton", _fact("f_paris_hilton", "Paris Hilton"))

    assert idx.candidates("Who wrote Romeo and Juliet?") == ([], [])
    assert idx.candidates("Iranian cinema is famous.") == ([], [])
    assert idx.candidates("Parisda Hilton visited today.") == ([], [])


def test_exact_beats_suffix_beats_fuzzy_and_longer_wins():
    idx = SubjectIndex()
    idx.add("f_paris", _fact("f_paris", "Paris"))
    idx.add("f_ph", _fact("f_ph", "Paris Hilton"))
    assert idx.candidates("Paris Hilton's dog")[0] == ["f_ph"]

    idx2 = SubjectIndex()
    idx2.add("f_rob", _fact("f_rob", "Robert Smith"))
    idx2.add("f_roba", _fact("f_roba", "Roberta Smith"))
    assert idx2.candidates("Robert Smith works for")[0] == ["f_rob"]

    idx3 = SubjectIndex()
    idx3.add("f_alm", _fact("f_alm", "Almanya"))
    idx3.add("f_almn", _fact("f_almn", "Almanyanın"))
    assert idx3.candidates("Almanyanın başkenti")[0] == ["f_almn"]


def test_remove_refcounts_shared_subjects_and_tokens():
    idx = SubjectIndex()
    idx.add("f1", _fact("f1", "Paris", "The mayor of Paris is"))
    idx.add("f2", _fact("f2", "Paris", "The twin of Paris is"))
    idx.add("f3", _fact("f3", "Paris Hilton", "Paris Hilton lives in"))
    assert len(idx) == 3

    idx.remove("f1")
    assert len(idx) == 2
    assert idx.candidates("Paris is great")[0] == ["f2"]
    assert idx.candidates("Paris Hilton is here")[0] == ["f3"]

    idx.remove("f2")
    assert len(idx) == 1
    assert "paris" not in idx._by_subject
    assert "paris" in idx._token_to_subjects
    assert idx.candidates("Paris is great") == ([], [])
    assert idx.candidates("Paris Hilton is here")[0] == ["f3"]

    idx.remove("f3")
    assert len(idx) == 0
    assert idx._by_subject == {}
    assert idx._token_to_subjects == {}
    assert idx._delete_index == {}


def test_accessors_exact_named_entries_and_phrasing_updates():
    idx = SubjectIndex()
    e1 = _fact(
        "f1",
        "İstanbul",
        "İstanbul was founded in",
        aliases=["Constantinople", "ist", "old city"],
    )
    e2 = _fact("f2", "Morven", "Morven is in")
    idx.add("f1", e1, phrasings=["When was İstanbul founded?"], rewrites=["r1"])
    idx.add("f2", e2)

    assert idx.get_entry("f1") == e1
    assert idx.subject_of("f1") == "İstanbul"
    assert idx.get_phrasings("f1") == ["When was İstanbul founded?"]
    assert idx.get_rewrites("f1") == ["r1"]

    idx.update_phrasings("f1", ["p1", "p2"])
    assert idx.get_phrasings("f1") == ["p1", "p2"]

    assert idx.entries_for_exact_subject("istanbul") == ["f1"]
    assert idx.entries_for_exact_subject("I\u0307stanbul") == ["f1"]
    assert idx.entries_for_exact_subject("Constantinople") == ["f1"]
    assert idx.entries_for_exact_subject("ist") == []

    # exact_named_entries only returns tier-2 exact word-boundary matches
    assert idx.exact_named_entries("Tell me about İstanbul'da today.") == ["f1"]
    assert idx.exact_named_entries("Tell me about İstanbulda today.") == []
    assert idx.exact_named_entries("Can you say more?") == []
    assert idx.exact_named_entries("Tell me about Morven.") == ["f2"]

    with pytest.raises(KeyError):
        idx.remove("missing")


def test_insertion_order_invariance():
    facts = []
    prefixes = ["Paris", "London", "Berlin", "Vienna", "Prague"]
    for i in range(50):
        base = prefixes[i % len(prefixes)]
        subj = base if i < 5 else f"{base} District{i}"
        facts.append(_fact(f"id_{i:02d}", subj, f"Fact {i % 7} about {subj} is"))

    queries = [
        "Paris is lovely.",
        "Paris District10'da ne var?",
        "Berlin District12 was visited.",
        "Prague Distict14 has a bridge.",
        "London and Vienna are capitals.",
        "Unknown Entity in nowhere.",
    ]

    rng = random.Random(42)
    shuffled = list(facts)
    rng.shuffle(shuffled)

    orders = [facts, list(reversed(facts)), shuffled]
    results_per_order = []
    for order in orders:
        idx = SubjectIndex()
        for f in order:
            idx.add(f["id"], f)
        results_per_order.append([idx.candidates(q) for q in queries])

    assert results_per_order[0] == results_per_order[1] == results_per_order[2]


def test_parity_with_router_v4():
    rng = random.Random(123)
    base_names = [
        "Danielle Darrieux",
        "Jean Galland",
        "Jean-Luc Picard",
        "Barack Obama",
        "Paris",
        "Paris Hilton",
        "Robert Smith",
        "Roberta Smith",
        "Siena",
        "Paul Klee",
        "Morven",
        "U.S.",
        "St. John",
        "O'Brien",
        "Mount Fuji",
        "New Zealand",
        "South Korea",
        "Albert Einstein",
        "Marie Curie",
        "Ada Lovelace",
    ]
    facts = []
    for i in range(100):
        if i < len(base_names):
            subj = base_names[i]
        elif i % 3 == 0:
            subj = f"Alpha{i} Beta{i}"
        elif i % 3 == 1:
            subj = f"Gamma-{i} Delta_City"
        else:
            subj = f"Entity{i} North{i} Tower"
        aliases = []
        if i % 5 == 0:
            aliases.append(f"Alias{i}Name")
            aliases.append("low")
            aliases.append("AB")
        probe = f"The property {i % 11} of {subj} is"
        facts.append(_fact(f"f{i:03d}", subj, probe, aliases=aliases))

    queries = []
    for f in facts[:60]:
        queries.append(f["probe"])
        queries.append(f"In 1990 something happened. {f['probe']}")
    # Typos, aliases, prefixes, ties, partials, non-matching up to 200 queries
    extra_queries = [
        "The mother tongue of Danielle Darieux is",
        "The mother of Paris Hiltn is",
        "Robert Smith works for",
        "Roberta Smith works for",
        "Siena is lovely. The mayor of Paris is",
        "Paris Hilton's dog is happy",
        "The mother tongue of Alias0Name is",
        "The mother tongue of Alias5Name is",
        "The mother tongue of low is",
        "The mother tongue of AB is",
        "Jean Luc Picard commands the ship",
        "St John is an island",
        "What is the U.S. capital?",
        "The U.S.A. is large",
        "O'Brien's famous book",
        "Can you say more?",
        "Tell me about Morven.",
        "Darrieux was famous",
        "Picard was famous",
        "Who is Muku-75?",
    ]
    queries.extend(extra_queries)
    while len(queries) < 200:
        f = rng.choice(facts)
        toks = f["subject"].split()
        if len(toks) > 1 and len(queries) % 2 == 0:
            # Partial subject (must not match multi-word subject)
            queries.append(f"{toks[0]} was famous here")
        else:
            # Typo on >=5 char last token or unrelated query
            last = toks[-1]
            if len(last) >= 6:
                typo = last[:-2] + last[-1] + last[-2]
                queries.append(f"Question about {' '.join(toks[:-1] + [typo])} today")
            else:
                queries.append(f"Unrelated question number {len(queries)}")
    queries = queries[:200]

    r4 = RouterV4(_StubEncoder(), facts, tau=0.5)
    idx = SubjectIndex(morphology=False)
    for f in facts:
        idx.add(f["id"], f)

    for q in queries:
        r4_ids_idx, r4_spans = r4.candidates(q)
        r4_fids = [facts[j]["id"] for j in r4_ids_idx]
        idx_fids, idx_spans = idx.candidates(q)
        assert (idx_fids, idx_spans) == (r4_fids, r4_spans), f"Mismatch on {q!r}"


def _synth_word(prefix: str, seed: int) -> str:
    chars = []
    x = seed
    for _ in range(6):
        chars.append(chr(97 + (x % 26)))
        x //= 26
    return prefix + "".join(chars)


def test_scale_100k_lookup_and_incremental_mutation():
    idx = SubjectIndex()
    n = 100_000

    # 100,000 distinct 2-word subjects across a 20,000-token vocabulary.
    first_pool = [_synth_word("al", i * 197 + 3) for i in range(10_000)]
    second_pool = [_synth_word("be", i * 251 + 5) for i in range(10_000)]

    for i in range(n):
        w1 = first_pool[i % 10_000]
        w2 = second_pool[(i // 10_000 * 97 + i) % 10_000]
        subj = f"{w1} {w2}"
        idx.add(f"f{i}", {"id": f"f{i}", "subject": subj, "probe": f"{subj} is"})

    assert len(idx) == n

    hit_queries = []
    for i in range(0, 10_000, 100):
        w1 = first_pool[i % 10_000]
        w2 = second_pool[(i // 10_000 * 97 + i) % 10_000]
        hit_queries.append(f"What is the value of {w1} {w2} today?")

    miss_queries = [
        f"What is the unrelated topic {_synth_word('qx', i * 313 + 7)} {_synth_word('vz', i * 353 + 11)}?"
        for i in range(100)
    ]

    # Warm up regex/JIT caches briefly, then measure 200 queries.
    _ = idx.candidates(hit_queries[0])
    _ = idx.candidates(miss_queries[0])

    latencies_ms = []
    for q in hit_queries:
        t0 = time.perf_counter()
        fids, _ = idx.candidates(q)
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)
        assert fids
    for q in miss_queries:
        t0 = time.perf_counter()
        fids, _ = idx.candidates(q)
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)
        assert fids == []

    median_lookup_ms = statistics.median(latencies_ms)
    assert (
        median_lookup_ms < 5.0
    ), f"100k median lookup {median_lookup_ms:.3f} ms >= 5.0 ms"

    mut_latencies_ms = []
    for k in range(50):
        fid = f"dyn_{k}"
        entry = {
            "id": fid,
            "subject": f"Zeta{k:04d} Omega{k:04d}",
            "probe": f"Zeta{k:04d} Omega{k:04d} is",
        }
        t0 = time.perf_counter()
        idx.add(fid, entry)
        idx.remove(fid)
        mut_latencies_ms.append((time.perf_counter() - t0) * 1000.0)

    median_mut_ms = statistics.median(mut_latencies_ms)
    assert (
        median_mut_ms < 1.0
    ), f"100k median add+remove {median_mut_ms:.3f} ms >= 1.0 ms"
