"""Unit tests for Stage-2 verifiers and LangSplitScorer (Router vNext)."""

from __future__ import annotations

import copy
import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import sentence_transformers
import torch

from relic.verifier import (
    VERIFIERS,
    FactVerifier,
    LangSplitScorer,
    NliVerifier,
    RerankerVerifier,
    format_fact_text,
    format_nli_pair,
    is_turkish_query,
    make_verifier,
)


def _entry(
    subject: str = "Danielle Darrieux",
    probe: str = "The mother tongue of Danielle Darrieux is",
    answer: str = "French",
    teach: str | None = None,
) -> dict:
    return {
        "id": "f1",
        "subject": subject,
        "probe": probe,
        "answer": answer,
        "teach": teach or f"{probe} {answer}.",
    }


def test_format_fact_text_includes_sorted_phrasings_and_optional_rewrites():
    entry = _entry()
    out_a = format_fact_text(
        entry,
        phrasings=[
            "Which language is Danielle Darrieux's native tongue?",
            "Darrieux native language",
            "Darrieux native language",
        ],
        rewrites=["Rewrite B", "Rewrite A"],
    )
    out_b = format_fact_text(
        entry,
        phrasings=[
            "Darrieux native language",
            "Which language is Danielle Darrieux's native tongue?",
        ],
        rewrites=["Rewrite A", "Rewrite B"],
    )
    assert out_a == out_b
    assert entry["teach"].strip() in out_a
    assert f"(Answer: {entry['answer']})" in out_a
    assert (
        "| Also: Darrieux native language -> French; Which language is Danielle Darrieux's native tongue? -> French"
        in out_a
    )
    assert "Rewrite A" not in out_a
    assert "Rewrite B" not in out_a

    with_rewrites_1 = format_fact_text(
        entry,
        phrasings=["Darrieux native language"],
        rewrites=["Rewrite B", "Rewrite A", "Rewrite A"],
        use_rewrites=True,
    )
    with_rewrites_2 = format_fact_text(
        entry,
        phrasings=["Darrieux native language"],
        rewrites=["Rewrite A", "Rewrite B"],
        use_rewrites=True,
    )
    assert with_rewrites_1 == with_rewrites_2
    assert with_rewrites_1.endswith("| Rewrites: Rewrite A; Rewrite B")


def test_format_nli_pair_uses_plural_safe_hypothesis():
    entry = _entry(
        subject="Alan Turing",
        probe="Alan Turing is known for",
        answer="computer science",
        teach="Alan Turing is known for computer science.",
    )
    clause = "What fields is Alan Turing known for?"
    premise_a, hyp = format_nli_pair(
        clause,
        entry,
        phrasings=["Turing worked in", "Turing's field was"],
        rewrites=["Rewrite 2", "Rewrite 1"],
    )
    premise_b, hyp_b = format_nli_pair(
        clause,
        entry,
        phrasings=["Turing's field was", "Turing worked in"],
    )
    assert premise_a == premise_b
    assert hyp == hyp_b
    assert hyp == f'"{entry["answer"]}" is a correct answer to: {clause}'
    assert "The answer to the question" not in hyp
    assert "Alan Turing is known for computer science." in premise_a
    assert "Alternate phrasing: Turing worked in (computer science)." in premise_a
    assert "Alternate phrasing: Turing's field was (computer science)." in premise_a
    assert "Rewrite 1" not in premise_a

    premise_rw, _ = format_nli_pair(
        clause,
        entry,
        rewrites=["Rewrite 2", "Rewrite 1"],
        use_rewrites=True,
    )
    assert "Rewrite 1" in premise_rw
    assert premise_rw.index("Rewrite 1") < premise_rw.index("Rewrite 2")


def test_reranker_verifier_scores_independently_with_sigmoid_and_cache(monkeypatch):
    calls: list[list[tuple[str, str]]] = []

    class FakeConfig:
        _commit_hash = "commit-rerank-001"

    class FakeCrossEncoder:
        def __init__(self, model_id, revision=None, device=None, **kwargs):
            self.model_id = model_id
            self.revision = revision
            self.device = device
            self.kwargs = kwargs
            self.config = FakeConfig()

        def predict(self, pairs, batch_size=128, show_progress_bar=False):
            calls.append(list(pairs))
            logits = []
            for _, fact_text in pairs:
                if "French" in fact_text:
                    logits.append(2.0)
                else:
                    logits.append(-2.0)
            return np.array(logits, dtype=np.float32)

    monkeypatch.setattr(sentence_transformers, "CrossEncoder", FakeCrossEncoder)

    verifier = RerankerVerifier(device="cpu", fp16=True)
    assert isinstance(verifier, FactVerifier)
    assert verifier.revision == "commit-rerank-001"
    assert verifier.use_rewrites is True

    entry_a = _entry(answer="French", teach="Danielle Darrieux speaks French.")
    entry_b = _entry(answer="German", teach="Danielle Darrieux speaks German.")

    item_a = {
        "clause": "What language does she speak?",
        "entry": entry_a,
        "phrasings": [],
        "rewrites": [],
    }
    item_b = {
        "clause": "What language does she speak?",
        "entry": entry_b,
        "phrasings": [],
        "rewrites": [],
    }

    scores_both = verifier.score_batch([item_a, item_b])
    expected_a = 1.0 / (1.0 + math.exp(-2.0))
    expected_b = 1.0 / (1.0 + math.exp(2.0))
    assert scores_both[0] == pytest.approx(expected_a, abs=1e-6)
    assert scores_both[1] == pytest.approx(expected_b, abs=1e-6)
    assert 0.0 < scores_both[1] < 0.5 < scores_both[0] < 1.0
    assert len(calls) == 1

    # Repeated pairs hit internal cache without calling predict again
    scores_cached = verifier.score_batch([item_a])
    assert scores_cached == [scores_both[0]]
    assert len(calls) == 1

    # Fresh verifier scoring only candidate A produces identical score
    fresh_verifier = RerankerVerifier(device="cpu", fp16=False)
    assert fresh_verifier.score_batch([]) == []
    scores_solo = fresh_verifier.score_batch([item_a])
    assert scores_solo[0] == pytest.approx(scores_both[0], abs=1e-7)

    # Verify fp16 model_kwargs only passed when device != "cpu" and fp16=True
    cuda_verifier = RerankerVerifier(device="cuda", fp16=True)
    assert "model_kwargs" in cuda_verifier.model.kwargs
    assert "model_kwargs" not in verifier.model.kwargs

    # Verify use_rewrites=False ignores item["rewrites"] even when populated
    no_rw = RerankerVerifier(device="cpu", use_rewrites=False)
    rw_item = {
        "clause": "What language does she speak?",
        "entry": entry_a,
        "phrasings": [],
        "rewrites": ["Should not appear"],
    }
    assert "Should not appear" not in no_rw._make_pair(rw_item)[1]
    assert "Should not appear" in verifier._make_pair(rw_item)[1]


def test_nli_verifier_extracts_entailment_and_entail_minus_contra(monkeypatch):
    calls: list[list[tuple[str, str]]] = []

    class FakeConfig:
        _commit_hash = "commit-nli-001"
        id2label = {0: "contradiction", 1: "neutral", 2: "entailment"}

    class FakeCrossEncoder:
        def __init__(self, model_id, revision=None, device=None, **kwargs):
            self.config = FakeConfig()

        def predict(self, pairs, batch_size=128, show_progress_bar=False):
            calls.append(list(pairs))
            rows = []
            for _, hyp in pairs:
                if '"French"' in hyp:
                    rows.append([0.2, 0.5, 2.5])  # strong entailment
                else:
                    rows.append([2.2, 0.3, -0.5])  # strong contradiction
            return np.array(rows, dtype=np.float32)

    monkeypatch.setattr(sentence_transformers, "CrossEncoder", FakeCrossEncoder)

    entry_a = _entry(answer="French", teach="Danielle Darrieux speaks French.")
    entry_b = _entry(answer="Spanish", teach="Danielle Darrieux speaks French.")
    items = [
        {
            "clause": "What is her mother tongue?",
            "entry": entry_a,
            "phrasings": [],
            "rewrites": [],
        },
        {
            "clause": "What is her mother tongue?",
            "entry": entry_b,
            "phrasings": [],
            "rewrites": [],
        },
    ]

    v_entail = NliVerifier(device="cpu", mode="entailment")
    assert isinstance(v_entail, FactVerifier)
    assert v_entail.use_rewrites is True
    scores_e = v_entail.score_batch(items)

    def _softmax(xs):
        m = max(xs)
        ex = [math.exp(x - m) for x in xs]
        s = sum(ex)
        return [v / s for v in ex]

    p_a = _softmax([0.2, 0.5, 2.5])
    p_b = _softmax([2.2, 0.3, -0.5])
    assert scores_e[0] == pytest.approx(p_a[2], abs=1e-6)
    assert scores_e[1] == pytest.approx(p_b[2], abs=1e-6)
    assert len(calls) == 1

    # Cache hit on repeat
    assert v_entail.score_batch(items) == scores_e
    assert len(calls) == 1

    v_diff = NliVerifier(device="cpu", mode="entail_minus_contra")
    scores_d = v_diff.score_batch(items)
    assert scores_d[0] == pytest.approx(p_a[2] - p_a[0], abs=1e-6)
    assert scores_d[1] == pytest.approx(p_b[2] - p_b[0], abs=1e-6)
    assert scores_d[1] < 0.0 < scores_d[0]


def test_verifier_config_id_includes_model_revision_and_mode(monkeypatch):
    class FakeCrossEncoder:
        def __init__(self, model_id, revision=None, device=None, **kwargs):
            class _Cfg:
                id2label = {0: "CONTRADICTION", 1: "NEUTRAL", 2: "ENTAILMENT"}

            self.config = _Cfg()

    monkeypatch.setattr(sentence_transformers, "CrossEncoder", FakeCrossEncoder)

    r1 = RerankerVerifier(
        model_id="m/a", revision="rev1", device="cpu", use_rewrites=False
    )
    r2 = RerankerVerifier(
        model_id="m/b", revision="rev1", device="cpu", use_rewrites=False
    )
    r3 = RerankerVerifier(
        model_id="m/a", revision="rev2", device="cpu", use_rewrites=False
    )
    r4 = RerankerVerifier(
        model_id="m/a", revision="rev1", device="cpu", use_rewrites=True
    )

    assert len({r1.config_id(), r2.config_id(), r3.config_id(), r4.config_id()}) == 4

    n1 = NliVerifier(
        model_id="m/nli",
        revision="rev1",
        device="cpu",
        mode="entailment",
        use_rewrites=False,
    )
    n2 = NliVerifier(
        model_id="m/nli",
        revision="rev1",
        device="cpu",
        mode="entail_minus_contra",
        use_rewrites=False,
    )
    n3 = NliVerifier(
        model_id="m/nli",
        revision="rev1",
        device="cpu",
        mode="entailment",
        use_rewrites=True,
    )

    assert len({n1.config_id(), n2.config_id(), n3.config_id()}) == 3
    assert n1.config_id() != r1.config_id()

    assert set(VERIFIERS) == {"bge_m3", "mdeberta_nli", "qwen3_reranker"}
    assert isinstance(make_verifier("bge_m3", device="cpu"), RerankerVerifier)
    assert isinstance(make_verifier("mdeberta_nli", device="cpu"), NliVerifier)
    with pytest.raises(KeyError):
        make_verifier("unknown_verifier", device="cpu")
    with pytest.raises(ValueError):
        NliVerifier(device="cpu", mode="invalid_mode")


def test_is_turkish_query_and_lang_split_scorer():
    assert is_turkish_query("Fransa'nın başkenti neresidir?") is True
    assert is_turkish_query("What is the capital of France?") is False
    assert is_turkish_query("Paris nerede?") is True
    assert is_turkish_query("I\u0307stanbul") is True

    class RecordingScorer:
        def __init__(self, tag: str, value: float):
            self.tag = tag
            self.value = value
            self.queries: list[str] = []

        def sims(self, query: str, keys: list[str]) -> list[float]:
            self.queries.append(query)
            return [self.value for _ in keys]

    en_scorer = RecordingScorer("en", 0.9)
    tr_scorer = RecordingScorer("tr", 0.4)
    split = LangSplitScorer(en_scorer, tr_scorer)

    assert split.sims("What is the capital of France?", ["k1", "k2"]) == [0.9, 0.9]
    assert split.sims("Paris nerede?", ["k1"]) == [0.4]
    assert en_scorer.queries == ["What is the capital of France?"]
    assert tr_scorer.queries == ["Paris nerede?"]

    oracle_en = LangSplitScorer(en_scorer, tr_scorer, force_lang="en")
    oracle_tr = LangSplitScorer(en_scorer, tr_scorer, force_lang="tr")
    assert oracle_en.sims("Paris nerede?", ["k1"]) == [0.9]
    assert oracle_tr.sims("What is the capital of France?", ["k1"]) == [0.4]
    with pytest.raises(ValueError):
        LangSplitScorer(en_scorer, tr_scorer, force_lang="de")


class FakeVerifier:
    """Deterministic FactVerifier stub tracking calls and scoring from a lookup table."""

    model_id = "fake/verifier"
    revision = "rev-0"

    def __init__(
        self,
        scores: dict[tuple[str, str], float] | None = None,
        config_id: str = "fake-verifier",
    ):
        self.scores = dict(scores or {})
        self._config_id = config_id
        self.calls = 0
        self.batches: list[list[dict]] = []

    def config_id(self) -> str:
        return self._config_id

    def score_batch(self, items: list[dict]) -> list[float]:
        self.calls += 1
        self.batches.append(items)
        out = []
        for item in items:
            fid = item["entry"]["id"]
            clause = item["clause"]
            if (clause, fid) in self.scores:
                out.append(self.scores[(clause, fid)])
            else:
                out.append(self.scores.get(("*", fid), 0.0))
        return out


def test_two_stage_zero_verifier_calls_on_unknown_subject():
    from relic.router import SubjectIndex, TwoStageRouter

    idx = SubjectIndex()
    idx.add(
        "f1",
        _entry(
            subject="Danielle Darrieux",
            probe="The mother tongue of Danielle Darrieux is",
            answer="French",
        ),
    )
    verifier = FakeVerifier({("*", "f1"): 0.99})
    router = TwoStageRouter(idx, verifier, tau=0.5)

    fid, score = router.route("What is the capital of France?")
    assert (fid, score) == (None, 0.0)
    assert verifier.calls == 0
    assert router.score("Who is Muku-75?") == ([], [])
    assert verifier.calls == 0


def test_two_stage_passes_up_to_k_candidates_directly_without_shortlist():
    from relic.router import SubjectIndex, TwoStageRouter

    idx = SubjectIndex()
    e1 = {
        "id": "f1",
        "subject": "Ann",
        "probe": "Ann lives in",
        "answer": "Paris",
        "teach": "Ann lives in Paris.",
    }
    e2 = {
        "id": "f2",
        "subject": "Ann",
        "probe": "The mother tongue of Ann is",
        "answer": "French",
        "teach": "The mother tongue of Ann is French.",
    }
    e3 = {
        "id": "f3",
        "subject": "Ann",
        "probe": "Ann works at",
        "answer": "CERN",
        "teach": "Ann works at CERN.",
    }
    idx.add("f1", e1)
    idx.add("f2", e2, phrasings=["What is Ann's native language?"])
    idx.add("f3", e3)

    verifier = FakeVerifier({("*", "f1"): 0.2, ("*", "f2"): 0.85, ("*", "f3"): 0.4})
    router = TwoStageRouter(
        idx, verifier, tau=0.6, shortlist_scorer=None, shortlist_k=8
    )

    fid, score = router.route("In 2020 she moved. What is Ann's mother tongue?")
    assert fid == "f2"
    assert score == pytest.approx(0.85)
    assert verifier.calls == 1
    assert len(verifier.batches[0]) == 3
    # Clause scoping strips leading sentence
    assert all(
        item["clause"] == "What is Ann's mother tongue?" for item in verifier.batches[0]
    )
    f2_item = next(it for it in verifier.batches[0] if it["entry"]["id"] == "f2")
    assert f2_item["phrasings"] == ["What is Ann's native language?"]


def test_two_stage_relation_tau_override_and_content_tie_break():
    from relic.router import SubjectIndex, TwoStageRouter

    e_a = {
        "id": "id_b",
        "subject": "Ann",
        "probe": "Ann speaks",
        "answer": "French",
        "teach": "Ann speaks French.",
        "relation": "P37",
    }
    e_b = {
        "id": "id_a",
        "subject": "Ann",
        "probe": "Ann works in",
        "answer": "Lyon",
        "teach": "Ann works in Lyon.",
        "relation": "P19",
    }

    # Tied verifier scores must break by content order regardless of insertion order
    picks = []
    for order in ([e_a, e_b], [e_b, e_a]):
        idx = SubjectIndex()
        for e in order:
            idx.add(e["id"], e)
        verifier = FakeVerifier({("*", "id_a"): 0.75, ("*", "id_b"): 0.75})
        router = TwoStageRouter(idx, verifier, tau=0.5, relation_tau={"P37": 0.85})
        # "Ann speaks" < "Ann works in" in content order, so id_b is first;
        # its score 0.75 < relation_tau["P37"]=0.85 so route() abstains while returning 0.75.
        fid, score = router.route("Tell me about Ann.")
        picks.append((fid, score))
    assert picks == [(None, 0.75), (None, 0.75)]

    # When score clears P37 threshold, content-first entry id_b wins in both orders
    winners = []
    for order in ([e_a, e_b], [e_b, e_a]):
        idx = SubjectIndex()
        for e in order:
            idx.add(e["id"], e)
        verifier = FakeVerifier({("*", "id_a"): 0.90, ("*", "id_b"): 0.90})
        router = TwoStageRouter(idx, verifier, tau=0.5, relation_tau={"P37": 0.85})
        fid, score = router.route("Tell me about Ann.")
        winners.append((fid, score))
    assert winners == [("id_b", 0.90), ("id_b", 0.90)]


def test_two_stage_proposition2_subject_disjoint_locality():
    from relic.router import SubjectIndex, TwoStageRouter

    idx = SubjectIndex()
    ann1 = {
        "id": "ann1",
        "subject": "Ann",
        "probe": "Ann was born in",
        "answer": "Rome",
        "teach": "Ann was born in Rome.",
    }
    ann2 = {
        "id": "ann2",
        "subject": "Ann",
        "probe": "Ann speaks",
        "answer": "Italian",
        "teach": "Ann speaks Italian.",
    }
    idx.add("ann1", ann1)
    idx.add("ann2", ann2)

    verifier = FakeVerifier(
        {("*", "ann1"): 0.88, ("*", "ann2"): 0.31, ("*", "bob1"): 0.99}
    )
    router = TwoStageRouter(idx, verifier, tau=0.5)

    base_scores = router.score("Where was Ann born?")
    base_route = router.route("Where was Ann born?")

    bob1 = {
        "id": "bob1",
        "subject": "Bob",
        "probe": "Bob was born in",
        "answer": "Berlin",
        "teach": "Bob was born in Berlin.",
    }
    router.add("bob1", bob1)
    assert router.score("Where was Ann born?") == base_scores
    assert router.route("Where was Ann born?") == base_route

    router.remove("bob1")
    assert router.score("Where was Ann born?") == base_scores
    assert router.route("Where was Ann born?") == base_route


def test_hub_entity_shortlist_deterministic_and_missing_scorer_fallback():
    from relic.router import SubjectIndex, TwoStageRouter

    class StubShortlistScorer:
        def __init__(self):
            self.calls: list[tuple[str, list[str]]] = []

        def sims(self, query: str, keys: list[str]) -> list[float]:
            self.calls.append((query, list(keys)))
            out = []
            for k in keys:
                if "capital" in k:
                    out.append(0.95)
                elif "phrasing_hit" in k:
                    out.append(0.85)
                elif "rewrite_hit" in k:
                    out.append(0.80)
                elif "tied_relation" in k:
                    out.append(0.60)
                else:
                    out.append(0.10)
            return out

    idx = SubjectIndex()
    # 12 entries on "United States" with deliberate non-content insertion order
    entries = []
    for i in range(12):
        entries.append(
            {
                "id": f"us_{i:02d}",
                "subject": "United States",
                "probe": f"United States attribute {i:02d} is",
                "answer": f"ans_{i:02d}",
                "teach": f"United States attribute {i:02d} is ans_{i:02d}.",
            }
        )
    # Give us_09 a probe hit, us_07 a phrasing hit, us_11 a rewrite hit,
    # and us_02 & us_05 equal tie scores (us_02 must win tie by content order).
    entries[9]["probe"] = "The capital of United States is"
    entries[9]["teach"] = "The capital of United States is Washington."
    entries[2]["probe"] = "United States tied_relation beta is"
    entries[5]["probe"] = "United States tied_relation zeta is"

    for e in reversed(entries):
        fid = e["id"]
        phrasings = ["United States phrasing_hit"] if fid == "us_07" else []
        rewrites = ["United States rewrite_hit"] if fid == "us_11" else []
        idx.add(fid, e, phrasings=phrasings, rewrites=rewrites)

    # (a) With stub shortlist_scorer, only top-4 (ties broken by content order) reach verifier
    scorer = StubShortlistScorer()
    verifier_a = FakeVerifier({("*", f"us_{i:02d}"): 0.7 for i in range(12)})
    router_a = TwoStageRouter(
        idx,
        verifier_a,
        tau=0.5,
        shortlist_scorer=scorer,
        shortlist_k=4,
        use_rewrites=False,
    )
    fids_a, _ = router_a.score("What is the capital of United States?")
    assert len(fids_a) == 4
    assert set(fids_a) == {"us_09", "us_07", "us_11", "us_02"}
    assert len(verifier_a.batches) == 1
    assert len(verifier_a.batches[0]) == 4
    # Rewrites were used in shortlist even though use_rewrites=False for Stage 2
    assert any("rewrite_hit" in k for _, keys in scorer.calls for k in keys)
    assert all(item["rewrites"] == [] for item in verifier_a.batches[0])

    # (b) With shortlist_scorer=None, all 12 candidates pass directly in content order
    verifier_b = FakeVerifier({("*", f"us_{i:02d}"): 0.4 for i in range(12)})
    verifier_b.scores[("*", "us_09")] = 0.95
    router_b = TwoStageRouter(
        idx, verifier_b, tau=0.5, shortlist_scorer=None, shortlist_k=4
    )
    fids_b, _ = router_b.score("What is the capital of United States?")
    expected_content_order, _ = idx.candidates("What is the capital of United States?")
    assert len(fids_b) == 12
    assert fids_b == expected_content_order
    assert router_b.route("What is the capital of United States?") == ("us_09", 0.95)


def test_resolve_reference_works_with_two_stage_router():
    from relic.router import SubjectIndex, TwoStageRouter, resolve_reference

    idx = SubjectIndex()
    idx.add(
        "f1",
        _entry(
            subject="Danielle Darrieux",
            probe="The mother tongue of Danielle Darrieux is",
            answer="French",
        ),
    )
    router = TwoStageRouter(idx, FakeVerifier(), tau=0.5)

    assert (
        resolve_reference(
            "What is her mother tongue?",
            ["Tell me about Danielle Darrieux."],
            router,
        )
        == "What is Danielle Darrieux's mother tongue?"
    )
    assert (
        resolve_reference(
            "What is her mother tongue?",
            ["Tell me about Danielle Darrieux.", "What about Angela Merkel?"],
            router,
        )
        == "What is her mother tongue?"
    )


def test_two_stage_use_rewrites_score_entry_and_mutations():
    from relic.router import SubjectIndex, TwoStageRouter

    idx = SubjectIndex()
    verifier = FakeVerifier({("Where was Ann born?", "f1"): 0.81, ("*", "f1"): 0.42})
    router = TwoStageRouter(idx, verifier, tau=0.5, use_rewrites=True)
    router.add(
        "f1",
        {
            "id": "f1",
            "subject": "Ann",
            "probe": "Ann was born in",
            "answer": "Rome",
            "teach": "Ann was born in Rome.",
        },
        phrasings=["Birthplace of Ann"],
        rewrites=["Where was Ann born?"],
    )
    router.update_phrasings("f1", ["Birthplace of Ann", "Ann birthplace"])

    s_scoped = router.score_entry(
        "Earlier sentence. Where was Ann born?", "f1", span=(28, 31)
    )
    assert s_scoped == pytest.approx(0.81)
    assert verifier.batches[-1][0]["rewrites"] == ["Where was Ann born?"]
    assert verifier.batches[-1][0]["phrasings"] == [
        "Birthplace of Ann",
        "Ann birthplace",
    ]

    s_full = router.score_entry("Ann was born in", "f1")
    assert s_full == pytest.approx(0.42)


def test_router_reexports_and_circular_import_orders():
    import relic.router as router_mod

    for name in (
        "SubjectIndex",
        "normalize_v2",
        "FactVerifier",
        "RerankerVerifier",
        "NliVerifier",
        "LangSplitScorer",
        "make_verifier",
        "TwoStageRouter",
    ):
        assert hasattr(router_mod, name), f"Missing re-export {name} on relic.router"

    code_router_first = (
        "import relic.router; "
        "from relic.router import SubjectIndex, normalize_v2, TwoStageRouter, make_verifier"
    )
    code_index_first = (
        "import relic.router_index; "
        "import relic.router; "
        "from relic.router import SubjectIndex, normalize_v2, TwoStageRouter"
    )
    for snippet in (code_router_first, code_index_first):
        proc = subprocess.run(
            [sys.executable, "-c", snippet],
            capture_output=True,
            text=True,
            check=False,
            cwd=Path(__file__).resolve().parents[1],  # -c looks here first
        )
        assert proc.returncode == 0, proc.stderr


def _make_store():
    from relic.ledger import DeltaStore

    store = DeltaStore.__new__(DeltaStore)
    store.base_hash = "base"
    store.router_config = "vnext-test"
    store.deltas, store.keys, store.notes = {}, {}, {}
    store.kl_lambda = 1.0
    return store


def _make_delta(seed: int = 0):
    g = torch.Generator().manual_seed(seed)
    return {
        "m.lora_A": {
            "A": torch.randn(2, 3, generator=g),
            "B": torch.randn(3, 2, generator=g),
        }
    }


def _fact(
    fid: str,
    subject: str,
    probe: str,
    answer: str,
    **extra,
) -> dict:
    return {
        "id": fid,
        "subject": subject,
        "probe": probe,
        "answer": answer,
        "teach": f"{probe} {answer}.",
        **extra,
    }


def test_vnext_ledger_requires_verifier_and_allows_scorer_none():
    from relic.ledger import Ledger

    store = _make_store()
    verifier = FakeVerifier()
    led = Ledger(
        store,
        scorer=None,
        tau=0.6,
        slot_theta=0.85,
        router_mode="vnext",
        verifier=verifier,
    )
    assert led.router_mode == "vnext"
    assert led.scorer is None
    assert led.rewrites == {}
    assert led.duplicate_theta == pytest.approx(0.6)

    with pytest.raises(ValueError, match="verifier"):
        Ledger(store, scorer=None, tau=0.6, slot_theta=0.85, router_mode="vnext")

    with pytest.raises(ValueError, match="router_mode"):
        Ledger(store, scorer=None, router_mode="unknown")


def test_vnext_slot_uses_verifier_and_exact_subject_only():
    from relic.ledger import Ledger

    verifier = FakeVerifier(
        {
            ("The birthplace of Ann is", "a"): 0.65,
            ("Ann's birthplace is", "a"): 0.75,
            ("Where was Ann born?", "a"): 0.90,
            ("istanbul nerede?", "ist1"): 0.70,
            ("*", "r1"): 0.99,
        }
    )
    led = Ledger(
        _make_store(),
        scorer=None,
        tau=0.6,
        slot_theta=0.85,
        router_mode="vnext",
        verifier=verifier,
    )

    assert (
        led.commit(_fact("a", "Ann", "Ann was born in", "Oslo"), _make_delta(1))[
            "action"
        ]
        == "insert"
    )
    # Same-answer write merges at duplicate_theta == tau (0.65 >= 0.6, < 0.85)
    dup = led.commit(_fact("b", "Ann", "The birthplace of Ann is", "Oslo"))
    assert dup["action"] == "duplicate" and dup["entry"] == "a"
    assert led.phrasings["a"] == ["The birthplace of Ann is"]

    # Different-answer write at 0.75 (< slot_theta=0.85) does NOT replace
    ins = led.commit(_fact("c", "Ann", "Ann's birthplace is", "Rome"))
    assert ins["action"] == "insert"
    assert sorted(led.entries) == ["a", "c"]

    # Different-answer write at 0.90 (>= slot_theta=0.85) replaces "a"
    upd = led.commit(_fact("d", "Ann", "Where was Ann born?", "Paris"))
    assert upd["action"] == "update" and upd["superseded"] == "a"

    # Turkish İ/ı exact match finds the slot
    led.commit(_fact("ist1", "İstanbul", "İstanbul nerede?", "Türkiye"))
    ist_dup = led.commit(_fact("ist2", "istanbul", "istanbul nerede?", "türkiye"))
    assert ist_dup["action"] == "duplicate" and ist_dup["entry"] == "ist1"

    # Fuzzy / suffix mismatch ("Rome" vs "Romeo", "İstanbul" vs "İstanbulda") must NOT merge
    led.commit(_fact("r1", "Rome", "Rome is in", "Italy"))
    calls_before = verifier.calls
    romeo = led.commit(_fact("r2", "Romeo", "Romeo is in", "Verona"))
    assert romeo["action"] == "insert"
    assert verifier.calls == calls_before
    ist_suffix = led.commit(_fact("ist3", "İstanbulda", "İstanbulda hava", "Güneşli"))
    assert ist_suffix["action"] == "insert"
    assert verifier.calls == calls_before


def test_vnext_write_stores_rewrites_only_when_winning_rung_uses_them(monkeypatch):
    import relic.ledger as ledger_mod
    from relic.adapters import pack_delta
    from relic.ledger import Ledger

    led = Ledger(
        _make_store(),
        scorer=None,
        tau=0.6,
        slot_theta=0.85,
        router_mode="vnext",
        verifier=FakeVerifier(),
        adapter_mode="legacy",
    )
    monkeypatch.setattr(
        ledger_mod,
        "train_adapter_packed",
        lambda store, pairs, seed: pack_delta(_make_delta(seed)),
    )
    monkeypatch.setattr(
        led,
        "_rewrites",
        lambda fact: [
            f"Rewrite 1 for {fact['subject']}",
            f"Rewrite 2 for {fact['subject']}",
        ],
    )

    # (a) Winning rung A1 (rewrites=True) stores generated rewrites
    monkeypatch.setattr(led.store, "_expert_kld", lambda d, p: 0.2)
    ev_a = led.write(_fact("a", "Ann", "Ann was born in", "Oslo"))
    assert ev_a["action"] == "insert" and ev_a["rung"] == "A1"
    assert led.rewrites["a"] == ["Rewrite 1 for Ann", "Rewrite 2 for Ann"]

    # (b) Winning rung A0 (rewrites=False) leaves led.rewrites["b"] == []
    klds = iter([2.0] * 6 + [0.2])
    monkeypatch.setattr(led.store, "_expert_kld", lambda d, p: next(klds))
    ev_b = led.write(_fact("b", "Bob", "Bob plays", "jazz"))
    assert ev_b["action"] == "insert" and ev_b["rung"] == "A0"
    assert led.rewrites["b"] == []


def test_vnext_rewrites_not_inherited_on_update_and_restored_on_revoke():
    from relic.ledger import Ledger

    verifier = FakeVerifier({("The birthplace of Ann is", "a"): 0.92})
    led = Ledger(
        _make_store(),
        scorer=None,
        tau=0.6,
        slot_theta=0.85,
        router_mode="vnext",
        verifier=verifier,
    )
    led.commit(
        _fact("a", "Ann", "Ann was born in", "Oslo"),
        _make_delta(1),
        rewrites=["Where was Ann born?", "Ann birth city"],
    )
    after_a = led.state_hash()
    assert led.rewrites == {"a": ["Where was Ann born?", "Ann birth city"]}

    upd = led.commit(
        _fact("b", "Ann", "The birthplace of Ann is", "Rome"),
        _make_delta(2),
    )
    assert upd["action"] == "update" and upd["superseded"] == "a"
    assert sorted(led.entries) == ["b"]
    assert led.rewrites == {"b": []}
    assert led._subject_index.get_rewrites("b") == []
    assert led.history["b"][0]["rewrites"] == ["Where was Ann born?", "Ann birth city"]

    rev = led.revoke("b")
    assert rev["restored"] == "a"
    assert sorted(led.entries) == ["a"]
    assert led.rewrites == {"a": ["Where was Ann born?", "Ann birth city"]}
    assert led._subject_index.get_rewrites("a") == [
        "Where was Ann born?",
        "Ann birth city",
    ]
    assert led.state_hash() == after_a


def test_vnext_duplicate_phrasing_updates_verifier_input_and_retract_undoes_it(
    monkeypatch,
):
    import relic.ledger as ledger_mod
    from relic.ledger import Ledger

    scores = {
        ("Birthplace of Ann", "a"): 0.70,
        ("Where was Ann born?", "a"): 0.88,
    }
    verifier = FakeVerifier(scores)
    led = Ledger(
        _make_store(),
        scorer=None,
        tau=0.6,
        slot_theta=0.85,
        router_mode="vnext",
        verifier=verifier,
    )
    ref = Ledger(
        _make_store(),
        scorer=None,
        tau=0.6,
        slot_theta=0.85,
        router_mode="vnext",
        verifier=FakeVerifier(scores),
    )

    f_a = _fact("a", "Ann", "Ann was born in", "Oslo")
    led.commit(f_a, _make_delta(1), rewrites=["Ann birth city"])
    ref.commit(f_a, _make_delta(1), rewrites=["Ann birth city"])
    before_dup = led.state_hash()
    assert before_dup == ref.state_hash()

    dup_ev = led.commit(_fact("b", "Ann", "Birthplace of Ann", "Oslo"))
    assert dup_ev["action"] == "duplicate"
    assert led._subject_index.get_phrasings("a") == ["Birthplace of Ann"]

    monkeypatch.setattr(ledger_mod, "serve_expert", lambda store, fid, q: "Oslo")
    monkeypatch.setattr(ledger_mod, "base_answer", lambda store, q: "unknown")

    out = led.ask("Where was Ann born?")
    assert out["entry"] == "a" and out["answer"] == "Oslo"
    assert verifier.batches[-1][0]["phrasings"] == ["Birthplace of Ann"]

    led.retract("b")
    assert led.phrasings["a"] == []
    assert led._subject_index.get_phrasings("a") == []
    assert led.state_hash() == before_dup == ref.state_hash()

    out_after = led.ask("Where was Ann born?")
    assert out_after["entry"] == "a"
    assert verifier.batches[-1][0]["phrasings"] == []


def test_retract_failure_restores_rewrites_and_subject_index(monkeypatch):
    from relic.ledger import Ledger

    verifier = FakeVerifier({("The birthplace of Ann is", "a"): 0.72})
    led = Ledger(
        _make_store(),
        scorer=None,
        tau=0.6,
        slot_theta=0.85,
        router_mode="vnext",
        verifier=verifier,
    )
    led.store.model = object()
    led.commit(
        _fact("a", "Ann", "Ann was born in", "Oslo"),
        _make_delta(1),
        rewrites=["Where was Ann born?"],
    )
    led.commit(_fact("b", "Ann", "The birthplace of Ann is", "Oslo"))
    led.commit(
        _fact("z", "Zed", "Zed plays", "jazz"),
        _make_delta(2),
        rewrites=["What instrument does Zed play?"],
    )

    pre_rewrites = {k: list(v) for k, v in led.rewrites.items()}
    pre_entries = dict(led.entries)
    pre_history = copy.deepcopy(led.history)
    pre_log = list(led.log)
    pre_delta_keys = set(led.store.deltas.keys())
    pre_hash = led.state_hash()
    pre_cands_ann = led.router.candidates("Ann was born in")
    pre_cands_zed = led.router.candidates("Zed plays")
    pre_phrasings_a = led._subject_index.get_phrasings("a")
    pre_rewrites_a = led._subject_index.get_rewrites("a")

    def boom(facts, cause):
        raise RuntimeError("replay exploded")

    monkeypatch.setattr(led, "_replay", boom)
    with pytest.raises(RuntimeError, match="replay exploded"):
        led.retract("a")

    assert led.rewrites == pre_rewrites
    assert led.entries == pre_entries
    assert led.history == pre_history
    assert led.log == pre_log
    assert set(led.store.deltas.keys()) == pre_delta_keys
    assert led.state_hash() == pre_hash
    assert led.router.candidates("Ann was born in") == pre_cands_ann
    assert led.router.candidates("Zed plays") == pre_cands_zed
    assert led._subject_index.get_phrasings("a") == pre_phrasings_a
    assert led._subject_index.get_rewrites("a") == pre_rewrites_a


def test_vnext_save_load_from_file_format3_and_hash_guards(tmp_path):
    from relic.ledger import Ledger

    verifier = FakeVerifier({("The birthplace of Ann is", "a"): 0.92})
    led = Ledger(
        _make_store(),
        scorer=None,
        tau=0.6,
        slot_theta=0.85,
        duplicate_theta=0.65,
        relation_tau={"P37": 0.8},
        shortlist_k=4,
        morphology=True,
        use_rewrites_in_verifier=True,
        router_mode="vnext",
        verifier=verifier,
    )
    led.commit(
        _fact("a", "Ann", "Ann was born in", "Oslo"),
        _make_delta(1),
        rewrites=["r1", "r2"],
    )
    led.commit(
        _fact("b", "Ann", "The birthplace of Ann is", "Rome"),
        _make_delta(2),
        rewrites=["r3"],
    )
    path = tmp_path / "vnext.ledger"
    led.save(path)

    raw = torch.load(path, map_location="cpu", weights_only=False)
    assert raw["format"] == 3
    assert raw["rewrites"] == {"b": ["r3"]}
    assert raw["history"]["b"][0]["rewrites"] == ["r1", "r2"]

    loaded = Ledger.from_file(path, _make_store(), verifier=FakeVerifier())
    assert loaded.router_mode == "vnext"
    assert loaded.state_hash() == led.state_hash()
    assert loaded.rewrites == {"b": ["r3"]}
    assert loaded.shortlist_k == 4
    assert loaded.use_rewrites_in_verifier is True
    assert loaded.router.candidates("Ann was born in")[0] == ["b"]

    with pytest.raises(ValueError, match="state hash"):
        Ledger.from_file(
            path,
            _make_store(),
            verifier=FakeVerifier(config_id="different-verifier"),
        )

    tampered_path = tmp_path / "tampered_rw.ledger"
    tampered = dict(raw)
    tampered["rewrites"] = {"b": ["tampered"]}
    torch.save(tampered, tampered_path)
    with pytest.raises(ValueError, match="state hash"):
        Ledger.from_file(tampered_path, _make_store(), verifier=FakeVerifier())

    tampered_hist_path = tmp_path / "tampered_hist_rw.ledger"
    tampered_hist = dict(raw)
    tampered_hist["history"] = {
        "b": [{**raw["history"]["b"][0], "rewrites": ["tampered_hist"]}]
    }
    torch.save(tampered_hist, tampered_hist_path)
    with pytest.raises(ValueError, match="state hash"):
        Ledger.from_file(tampered_hist_path, _make_store(), verifier=FakeVerifier())

    # Legacy format-2 file and format-3 guards leave live Ledger state untouched on failure
    with pytest.raises(ValueError, match="vnext"):
        legacy_led = Ledger(_make_store(), scorer=None, tau=0.6, slot_theta=0.85)
        legacy_led.load(path)


def test_load_failure_is_atomic_on_live_vnext_and_legacy_ledgers(tmp_path):
    from relic.ledger import Ledger

    # Live vnext ledger with committed state
    vnext_led = Ledger(
        _make_store(),
        scorer=None,
        tau=0.6,
        slot_theta=0.85,
        router_mode="vnext",
        verifier=FakeVerifier({("Birthplace of Ann", "live_a"): 0.75}),
    )
    vnext_led.commit(
        _fact("live_a", "Ann", "Ann was born in", "Oslo"),
        _make_delta(1),
        rewrites=["Where was Ann born?"],
    )
    vnext_led.commit(_fact("live_a_dup", "Ann", "Birthplace of Ann", "Oslo"))

    pre_vnext_entries = copy.deepcopy(vnext_led.entries)
    pre_vnext_rewrites = {k: list(v) for k, v in vnext_led.rewrites.items()}
    pre_vnext_deltas = set(vnext_led.store.deltas.keys())
    pre_vnext_config = vnext_led.store.router_config
    pre_vnext_log = list(vnext_led.log)
    pre_vnext_hash = vnext_led.state_hash()
    pre_vnext_cands_ann = vnext_led.router.candidates("Ann was born in")
    pre_vnext_cands_bob = vnext_led.router.candidates("Bob plays")

    # Separate v3 file with another subject/config
    other_store = _make_store()
    other_store.router_config = "other-vnext-cfg"
    other_v3 = Ledger(
        other_store,
        scorer=None,
        tau=0.6,
        slot_theta=0.85,
        router_mode="vnext",
        verifier=FakeVerifier(config_id="other-verifier"),
    )
    other_v3.commit(
        _fact("other_b", "Bob", "Bob plays", "chess"),
        _make_delta(2),
        rewrites=["What does Bob play?"],
    )
    wrong_verifier_v3 = tmp_path / "wrong_verifier_v3.ledger"
    other_v3.save(wrong_verifier_v3)

    # Matching verifier v3 file, then tampered rewrites
    same_verifier_v3 = Ledger(
        other_store,
        scorer=None,
        tau=0.6,
        slot_theta=0.85,
        router_mode="vnext",
        verifier=FakeVerifier(),
    )
    same_verifier_v3.commit(
        _fact("other_b", "Bob", "Bob plays", "chess"),
        _make_delta(2),
        rewrites=["What does Bob play?"],
    )
    valid_v3 = tmp_path / "valid_v3.ledger"
    same_verifier_v3.save(valid_v3)
    raw3 = torch.load(valid_v3, map_location="cpu", weights_only=False)
    raw3["rewrites"] = {"other_b": ["tampered"]}
    tampered_v3 = tmp_path / "tampered_v3.ledger"
    torch.save(raw3, tampered_v3)

    # Legacy v2 file, then tampered entries
    leg_src_store = _make_store()
    leg_src_store.router_config = "other-legacy-cfg"
    leg_src = Ledger(leg_src_store, scorer=None, tau=0.6, slot_theta=0.85)
    leg_src.commit(_fact("other_b", "Bob", "Bob plays", "chess"), _make_delta(3))
    valid_v2 = tmp_path / "valid_v2.ledger"
    leg_src.save(valid_v2)
    raw2 = torch.load(valid_v2, map_location="cpu", weights_only=False)
    raw2["entries"]["other_b"]["answer"] = "tampered"
    tampered_v2 = tmp_path / "tampered_v2.ledger"
    torch.save(raw2, tampered_v2)

    for bad_path in (tampered_v3, wrong_verifier_v3, tampered_v2):
        with pytest.raises(ValueError, match="state hash"):
            vnext_led.load(bad_path)
        assert vnext_led.entries == pre_vnext_entries
        assert vnext_led.rewrites == pre_vnext_rewrites
        assert set(vnext_led.store.deltas.keys()) == pre_vnext_deltas
        assert vnext_led.store.router_config == pre_vnext_config
        assert vnext_led.log == pre_vnext_log
        assert vnext_led.state_hash() == pre_vnext_hash
        assert vnext_led.router.candidates("Ann was born in") == pre_vnext_cands_ann
        assert vnext_led.router.candidates("Bob plays") == pre_vnext_cands_bob

    # Live legacy ledger with cached _router tuple
    legacy_led = Ledger(_make_store(), scorer=None, tau=0.6, slot_theta=0.85)
    legacy_led.commit(_fact("leg_a", "Ann", "Ann was born in", "Oslo"), _make_delta(4))
    pre_leg_router = legacy_led.router
    pre_leg_cands = pre_leg_router[0].candidates("Ann was born in")
    pre_leg_entries = copy.deepcopy(legacy_led.entries)
    pre_leg_rewrites = dict(legacy_led.rewrites)
    pre_leg_deltas = set(legacy_led.store.deltas.keys())
    pre_leg_config = legacy_led.store.router_config
    pre_leg_log = list(legacy_led.log)
    pre_leg_hash = legacy_led.state_hash()

    for bad_path, msg in ((tampered_v2, "state hash"), (valid_v3, "vnext")):
        with pytest.raises(ValueError, match=msg):
            legacy_led.load(bad_path)
        assert legacy_led.entries == pre_leg_entries
        assert legacy_led.rewrites == pre_leg_rewrites
        assert set(legacy_led.store.deltas.keys()) == pre_leg_deltas
        assert legacy_led.store.router_config == pre_leg_config
        assert legacy_led.log == pre_leg_log
        assert legacy_led.state_hash() == pre_leg_hash
        assert legacy_led._router is pre_leg_router
        assert legacy_led.router[0].candidates("Ann was born in") == pre_leg_cands


def test_vnext_incremental_index_never_rebuilds_from_scratch_on_commit_or_revoke(
    monkeypatch,
):
    from relic.ledger import Ledger
    from relic.router_index import SubjectIndex

    verifier = FakeVerifier(
        {
            ("Birthplace of Ann", "a"): 0.70,
            ("Ann's birth city is", "a"): 0.95,
        }
    )
    led = Ledger(
        _make_store(),
        scorer=None,
        tau=0.6,
        slot_theta=0.85,
        router_mode="vnext",
        verifier=verifier,
    )
    router_id = id(led._vnext_router)
    index_id = id(led._subject_index)
    assert led.router is led._vnext_router

    added_fids: list[str] = []
    removed_fids: list[str] = []
    orig_add = SubjectIndex.add
    orig_remove = SubjectIndex.remove

    def tracked_add(self, fid, entry, phrasings=(), rewrites=()):
        added_fids.append(fid)
        return orig_add(self, fid, entry, phrasings=phrasings, rewrites=rewrites)

    def tracked_remove(self, fid):
        removed_fids.append(fid)
        return orig_remove(self, fid)

    monkeypatch.setattr(SubjectIndex, "add", tracked_add)
    monkeypatch.setattr(SubjectIndex, "remove", tracked_remove)

    led.commit(_fact("z", "Zed", "Zed plays", "jazz"), _make_delta(1))
    assert added_fids == ["z"] and removed_fids == []
    assert id(led._vnext_router) == router_id and id(led._subject_index) == index_id

    led.commit(_fact("a", "Ann", "Ann was born in", "Oslo"), _make_delta(2))
    assert added_fids == ["z", "a"] and removed_fids == []
    assert id(led._vnext_router) == router_id and id(led._subject_index) == index_id

    # Duplicate write updates phrasings in place without add/remove
    led.commit(_fact("a_dup", "Ann", "Birthplace of Ann", "Oslo"))
    assert added_fids == ["z", "a"] and removed_fids == []
    assert id(led._vnext_router) == router_id and id(led._subject_index) == index_id

    # Update removes "a" and adds "b"; unrelated "z" is never touched
    led.commit(_fact("b", "Ann", "Ann's birth city is", "Rome"), _make_delta(3))
    assert added_fids == ["z", "a", "b"] and removed_fids == ["a"]
    assert id(led._vnext_router) == router_id and id(led._subject_index) == index_id

    # Revoke removes "b" and restores "a"; unrelated "z" is never touched
    led.revoke("b")
    assert added_fids == ["z", "a", "b", "a"] and removed_fids == ["a", "b"]
    assert id(led._vnext_router) == router_id and id(led._subject_index) == index_id

    # Retract duplicate updates phrasings without touching "z" or rebuilding
    led.retract("a_dup")
    assert added_fids == ["z", "a", "b", "a"] and removed_fids == ["a", "b"]
    assert id(led._vnext_router) == router_id and id(led._subject_index) == index_id

    # Revoke "a" removes only "a"
    led.revoke("a")
    assert removed_fids == ["a", "b", "a"]
    assert led.router is led._vnext_router
    assert id(led._vnext_router) == router_id and id(led._subject_index) == index_id


def test_vnext_ask_pronoun_resolution_threshold_sync_and_history_retract(
    monkeypatch, tmp_path
):
    import relic.ledger as ledger_mod
    from relic.ledger import Ledger

    verifier = FakeVerifier(
        {
            ("The mother tongue of Danielle Darrieux is", "a"): 0.80,
            ("What is Danielle Darrieux's mother tongue?", "a"): 0.80,
            ("The birthplace of Danielle Darrieux is", "a"): 0.95,
        }
    )
    led = Ledger(
        _make_store(),
        scorer=None,
        tau=0.75,
        slot_theta=0.90,
        relation_tau={"P103": 0.90},
        router_mode="vnext",
        verifier=verifier,
    )
    led.commit(
        {
            **_fact(
                "a",
                "Danielle Darrieux",
                "The mother tongue of Danielle Darrieux is",
                "French",
            ),
            "relation": "P103",
        },
        _make_delta(1),
        rewrites=["Native tongue of Danielle Darrieux"],
    )

    monkeypatch.setattr(ledger_mod, "serve_expert", lambda store, fid, q: "French")
    monkeypatch.setattr(ledger_mod, "base_answer", lambda store, q: "base")

    # relation_tau["P103"]=0.90 abstains on 0.80, then updating threshold routes
    abstained = led.ask(
        "What is her mother tongue?", history=["Tell me about Danielle Darrieux."]
    )
    assert abstained == {"answer": "base", "entry": None, "score": pytest.approx(0.80)}

    led.relation_tau = {"P103": 0.70}
    routed = led.ask(
        "What is her mother tongue?", history=["Tell me about Danielle Darrieux."]
    )
    assert routed == {"answer": "French", "entry": "a", "score": pytest.approx(0.80)}

    # Mutating tau after construction immediately updates led.router.tau and led.ask()
    led.relation_tau = {}
    led.tau = 0.85
    assert led.router.tau == pytest.approx(0.85)
    assert led.ask(
        "What is her mother tongue?", history=["Tell me about Danielle Darrieux."]
    ) == {"answer": "base", "entry": None, "score": pytest.approx(0.80)}

    led.tau = 0.75
    assert led.router.tau == pytest.approx(0.75)
    assert led.ask(
        "What is her mother tongue?", history=["Tell me about Danielle Darrieux."]
    ) == {"answer": "French", "entry": "a", "score": pytest.approx(0.80)}

    # Legacy format-2 file can still be loaded into a vnext ledger
    legacy = Ledger(_make_store(), scorer=None, tau=0.75, slot_theta=0.90)
    legacy.commit(_fact("leg1", "Paris", "Paris is in", "France"), _make_delta(4))
    leg_path = tmp_path / "legacy.ledger"
    legacy.save(leg_path)
    migrated = Ledger(
        _make_store(),
        scorer=None,
        tau=0.75,
        slot_theta=0.90,
        router_mode="vnext",
        verifier=FakeVerifier(),
    )
    migrated.load(leg_path)
    assert migrated.rewrites == {"leg1": []}
    assert migrated.router.candidates("Paris is in")[0] == ["leg1"]

    # History retract drops own write's rewrites from superseded snapshot
    led.commit(
        _fact(
            "d1",
            "Danielle Darrieux",
            "The birthplace of Danielle Darrieux is",
            "French",
        ),
        _make_delta(2),
    )
    # Supersede "a" with "b", keeping "a" (with its rewrites) in history
    led.commit(
        _fact(
            "b",
            "Danielle Darrieux",
            "The birthplace of Danielle Darrieux is",
            "English",
        ),
        _make_delta(3),
    )
    assert led.history["b"][0]["rewrites"] == ["Native tongue of Danielle Darrieux"]
    led.retract("a")
    assert led.history["b"][0]["entry"]["id"] == "d1"
    assert led.history["b"][0]["rewrites"] == []


# ---------------------------------------------------------------------------
# Task 5: Pre-Registered Routing-Only Evaluation Runner (confirm/router_vnext_eval.py)
# ---------------------------------------------------------------------------


def _import_router_vnext_eval():
    from pathlib import Path

    confirm_dir = str(
        Path(__file__).resolve().parents[1]
        / "sandbox"
        / "live_learning"
        / "confirm"
    )
    if confirm_dir not in sys.path:
        sys.path.insert(0, confirm_dir)
    import router_vnext_eval

    return router_vnext_eval


def _make_passing_report(
    *,
    bge_overrides: dict | None = None,
    mdeberta_overrides: dict | None = None,
    pairwise_e142: dict | None = None,
) -> dict:
    """Build a synthetic complete router_vnext_eval report where both vnext arms pass."""
    bge_ov = bge_overrides or {}
    md_ov = mdeberta_overrides or {}

    def _arm_main(ov):
        return {
            "counterfact": {
                "probe": {"routed": 0.99, "route_correct": 0.99},
                "paraphrase": {"routed": 0.96, "route_correct": 0.96},
                "synthetic_distractor": {"routed": 0.0},
                "neighborhood_E2": {"routed": 0.01},
                "other_relation_E3": {"routed": 0.04},
            },
            "zsre": {
                "probe": {"routed": 0.99, "route_correct": 0.99},
                "paraphrase": {"routed": 0.95, "route_correct": 0.95},
                "synthetic_distractor": {"routed": 0.0},
                "loc_question": {"routed": 0.0},
            },
            "mmlu_arc": {
                "n": 1000,
                "routed_counterfact": ov.get("mmlu_cf", 0),
                "routed_zsre": ov.get("mmlu_zs", 0),
                "routed_any": ov.get("mmlu_any", 0),
                "rate_any": ov.get("mmlu_any", 0) / 1000.0,
            },
            "minus_relenc": {
                "counterfact_paraphrase": {
                    "diff": 0.005,
                    "ci95": [-0.005, 0.015],
                    "lower_95_one_sided": ov.get("cf_para_lower", -0.003),
                },
                "zsre_paraphrase": {
                    "diff": 0.004,
                    "ci95": [-0.006, 0.014],
                    "lower_95_one_sided": ov.get("zs_para_lower", -0.004),
                },
            },
        }

    report = {
        "prereg": "SS164",
        "seed": 164,
        "boot": 10000,
        "arms": ["relenc", "vnext_bge", "vnext_mdeberta"],
        "main_test": {
            "relenc": {
                "counterfact": {
                    "paraphrase": {"routed": 0.955, "route_correct": 0.955},
                },
                "zsre": {
                    "paraphrase": {"routed": 0.946, "route_correct": 0.946},
                },
                "mmlu_arc": {
                    "n": 1000,
                    "routed_counterfact": 0,
                    "routed_zsre": 0,
                    "routed_any": 0,
                    "rate_any": 0.0,
                },
            },
            "vnext_bge": _arm_main(bge_ov),
            "vnext_mdeberta": _arm_main(md_ov),
        },
        "bmike": {
            "n_facts": 1031,
            "n_heldout_facts": 250,
            "column_a": {
                "auroc": {
                    "en": {
                        "relenc": {"auroc": 0.85, "ci95": [0.83, 0.87]},
                        "vnext_bge": {"auroc": 0.95, "ci95": [0.93, 0.97]},
                        "vnext_mdeberta": {"auroc": 0.94, "ci95": [0.92, 0.96]},
                    },
                    "tr": {
                        "relenc": {"auroc": 0.532, "ci95": [0.50, 0.56]},
                        "vnext_bge": {
                            "auroc": bge_ov.get("bmike_tr_auroc", 0.91),
                            "ci95": [0.89, 0.93],
                        },
                        "vnext_mdeberta": {
                            "auroc": md_ov.get("bmike_tr_auroc", 0.90),
                            "ci95": [0.88, 0.92],
                        },
                        "vnext_bge_minus_relenc": {
                            "diff": 0.378,
                            "ci95": [bge_ov.get("bmike_tr_auroc_lower", 0.34), 0.41],
                            "lower_95_one_sided": bge_ov.get(
                                "bmike_tr_auroc_lower", 0.34
                            ),
                        },
                        "vnext_mdeberta_minus_relenc": {
                            "diff": 0.368,
                            "ci95": [md_ov.get("bmike_tr_auroc_lower", 0.33), 0.40],
                            "lower_95_one_sided": md_ov.get(
                                "bmike_tr_auroc_lower", 0.33
                            ),
                        },
                    },
                },
                "operating_point": {
                    "relenc": {
                        "right_en_reph": 0.552,
                        "right_tr_src": 0.005,
                        "right_tr_reph": 0.005,
                        "right_tr": 0.005,
                        "e3_routed_en": 0.04,
                        "e3_routed_tr": 0.01,
                    },
                    "vnext_bge": {
                        "right_en_reph": bge_ov.get("bmike_en_reph", 0.80),
                        "right_tr": 0.65,
                        "en_reph_minus_relenc": {
                            "diff": 0.248,
                            "ci95": [bge_ov.get("bmike_en_reph_lower", 0.20), 0.29],
                            "lower_95_one_sided": bge_ov.get(
                                "bmike_en_reph_lower", 0.20
                            ),
                        },
                    },
                    "vnext_mdeberta": {
                        "right_en_reph": md_ov.get("bmike_en_reph", 0.78),
                        "right_tr": 0.63,
                        "en_reph_minus_relenc": {
                            "diff": 0.228,
                            "ci95": [md_ov.get("bmike_en_reph_lower", 0.18), 0.27],
                            "lower_95_one_sided": md_ov.get(
                                "bmike_en_reph_lower", 0.18
                            ),
                        },
                    },
                },
            },
            "column_b": {
                "operating_point": {
                    "relenc": {"right_tr": 0.01},
                    "vnext_bge": {
                        "right_tr": bge_ov.get("bmike_col_b_tr_recall", 0.82)
                    },
                    "vnext_mdeberta": {
                        "right_tr": md_ov.get("bmike_col_b_tr_recall", 0.80)
                    },
                }
            },
        },
        "near_neighbor": {
            "e142": {
                "n": {"legit": 48, "leak": 48},
                "arms": {
                    "relenc": {"auroc": 0.685, "ci95": [0.58, 0.79]},
                    "vnext_bge": {
                        "auroc": bge_ov.get("e142_auroc", 0.86),
                        "ci95": [0.78, 0.93],
                        "minus_relenc": {
                            "diff": 0.175,
                            "ci95": [bge_ov.get("e142_lower", 0.08), 0.27],
                            "lower_95_one_sided": bge_ov.get("e142_lower", 0.08),
                        },
                    },
                    "vnext_mdeberta": {
                        "auroc": md_ov.get("e142_auroc", 0.84),
                        "ci95": [0.76, 0.91],
                        "minus_relenc": {
                            "diff": 0.155,
                            "ci95": [md_ov.get("e142_lower", 0.06), 0.25],
                            "lower_95_one_sided": md_ov.get("e142_lower", 0.06),
                        },
                    },
                },
                "pairwise": (
                    pairwise_e142
                    if pairwise_e142 is not None
                    else {
                        "vnext_bge_minus_vnext_mdeberta": {
                            "diff": 0.02,
                            "ci95": [-0.04, 0.08],
                            "lower_95_one_sided": -0.03,
                        }
                    }
                ),
            },
            "e137_fresh": {
                "n_facts": 400,
                "arms": {
                    "relenc": {"near_routed": 0.146, "uniform_routed": 0.02},
                    "vnext_bge": {
                        "near_routed": bge_ov.get("e137_near", 0.08),
                        "uniform_routed": 0.01,
                    },
                    "vnext_mdeberta": {
                        "near_routed": md_ov.get("e137_near", 0.09),
                        "uniform_routed": 0.01,
                    },
                },
            },
        },
        "latency": {
            "relenc": {
                "gpu": {
                    "subject_matched": {"median_ms": 4.0, "iqr_ms": [3.5, 4.5]},
                    "never_routed": {"median_ms": 0.4, "iqr_ms": [0.3, 0.5]},
                }
            },
            "vnext_bge": {
                "gpu": {
                    "subject_matched": {
                        "median_ms": bge_ov.get("gpu_ms", 22.0),
                        "iqr_ms": [20.0, 24.0],
                    },
                    "never_routed": {
                        "median_ms": bge_ov.get("never_ms", 0.35),
                        "iqr_ms": [0.25, 0.45],
                    },
                }
            },
            "vnext_mdeberta": {
                "gpu": {
                    "subject_matched": {
                        "median_ms": md_ov.get("gpu_ms", 16.0),
                        "iqr_ms": [14.0, 18.0],
                    },
                    "never_routed": {
                        "median_ms": md_ov.get("never_ms", 0.30),
                        "iqr_ms": [0.20, 0.40],
                    },
                }
            },
        },
    }
    return report


def test_evaluate_promotion_rule_enforces_strict_author_thresholds():
    mod = _import_router_vnext_eval()
    evaluate_promotion_rule = mod.evaluate_promotion_rule

    # 1. Both pass; pairwise E142 CI crosses zero -> faster/lighter vnext_mdeberta wins
    res = evaluate_promotion_rule(_make_passing_report())
    assert res["arms"]["vnext_bge"]["passed"] is True
    assert res["arms"]["vnext_mdeberta"]["passed"] is True
    assert set(res["passing_arms"]) == {"vnext_bge", "vnext_mdeberta"}
    assert res["winner"] == "vnext_mdeberta"
    assert res["winner_reason"] == "faster_lighter_tiebreak"

    # 2. Both pass; pairwise E142 CI excludes zero in favor of vnext_bge -> vnext_bge wins
    res_sep = evaluate_promotion_rule(
        _make_passing_report(
            bge_overrides={"e142_auroc": 0.91},
            mdeberta_overrides={"e142_auroc": 0.82},
            pairwise_e142={
                "vnext_bge_minus_vnext_mdeberta": {
                    "diff": 0.09,
                    "ci95": [0.02, 0.16],
                    "lower_95_one_sided": 0.03,
                }
            },
        )
    )
    assert res_sep["winner"] == "vnext_bge"
    assert res_sep["winner_reason"] == "higher_e142_auroc"

    # 3. Stricter -0.01 EN non-inferiority margin: -0.012 MUST FAIL (would pass -0.02), -0.01 PASSES
    res_fail_en = evaluate_promotion_rule(
        _make_passing_report(bge_overrides={"cf_para_lower": -0.012})
    )
    assert res_fail_en["arms"]["vnext_bge"]["checks"]["en_paraphrase_cf"] is False
    assert res_fail_en["arms"]["vnext_bge"]["passed"] is False
    assert res_fail_en["winner"] == "vnext_mdeberta"

    res_fail_zs = evaluate_promotion_rule(
        _make_passing_report(bge_overrides={"zs_para_lower": -0.011})
    )
    assert res_fail_zs["arms"]["vnext_bge"]["checks"]["en_paraphrase_zsre"] is False
    assert res_fail_zs["arms"]["vnext_bge"]["passed"] is False

    res_boundary_en = evaluate_promotion_rule(
        _make_passing_report(
            bge_overrides={"cf_para_lower": -0.01, "zs_para_lower": -0.01}
        )
    )
    assert res_boundary_en["arms"]["vnext_bge"]["checks"]["en_noninferior"] is True
    assert res_boundary_en["arms"]["vnext_bge"]["passed"] is True

    # 4. MMLU/ARC routed == 1 MUST FAIL
    res_mmlu = evaluate_promotion_rule(
        _make_passing_report(bge_overrides={"mmlu_cf": 1, "mmlu_any": 1})
    )
    assert res_mmlu["arms"]["vnext_bge"]["checks"]["mmlu_arc_zero"] is False
    assert res_mmlu["arms"]["vnext_bge"]["passed"] is False

    # 5. BMIKE-53 thresholds: EN reph gain < 0.15, TR AUROC gain < 0.30, Col B TR recall < 0.75
    res_bmike_en = evaluate_promotion_rule(
        _make_passing_report(bge_overrides={"bmike_en_reph_lower": 0.149})
    )
    assert res_bmike_en["arms"]["vnext_bge"]["checks"]["bmike_en_reph_gain"] is False
    assert res_bmike_en["arms"]["vnext_bge"]["passed"] is False

    res_bmike_tr = evaluate_promotion_rule(
        _make_passing_report(bge_overrides={"bmike_tr_auroc_lower": 0.299})
    )
    assert res_bmike_tr["arms"]["vnext_bge"]["checks"]["bmike_tr_auroc_gain"] is False
    assert res_bmike_tr["arms"]["vnext_bge"]["passed"] is False

    res_bmike_b = evaluate_promotion_rule(
        _make_passing_report(bge_overrides={"bmike_col_b_tr_recall": 0.749})
    )
    assert res_bmike_b["arms"]["vnext_bge"]["checks"]["bmike_col_b_tr_recall"] is False
    assert res_bmike_b["arms"]["vnext_bge"]["passed"] is False

    # 6. Near-neighbor separation: E142 gain lower == 0.0 FAILS (> 0 required), E137 >= relenc FAILS
    res_e142 = evaluate_promotion_rule(
        _make_passing_report(bge_overrides={"e142_lower": 0.0})
    )
    assert res_e142["arms"]["vnext_bge"]["checks"]["e142_auroc_gain"] is False
    assert res_e142["arms"]["vnext_bge"]["passed"] is False

    res_e137 = evaluate_promotion_rule(
        _make_passing_report(bge_overrides={"e137_near": 0.146})
    )
    assert res_e137["arms"]["vnext_bge"]["checks"]["e137_fresh_near_drop"] is False
    assert res_e137["arms"]["vnext_bge"]["passed"] is False

    # 7. Speed: GPU > 30 ms FAILS (30.0 passes); never-routed >= 1.0 ms FAILS
    res_gpu_slow = evaluate_promotion_rule(
        _make_passing_report(bge_overrides={"gpu_ms": 30.1})
    )
    assert (
        res_gpu_slow["arms"]["vnext_bge"]["checks"]["gpu_subject_matched_latency"]
        is False
    )
    assert res_gpu_slow["arms"]["vnext_bge"]["passed"] is False

    res_gpu_edge = evaluate_promotion_rule(
        _make_passing_report(bge_overrides={"gpu_ms": 30.0})
    )
    assert (
        res_gpu_edge["arms"]["vnext_bge"]["checks"]["gpu_subject_matched_latency"]
        is True
    )

    res_never_slow = evaluate_promotion_rule(
        _make_passing_report(bge_overrides={"never_ms": 1.0})
    )
    assert (
        res_never_slow["arms"]["vnext_bge"]["checks"]["never_routed_latency"] is False
    )
    assert res_never_slow["arms"]["vnext_bge"]["passed"] is False

    # 8. Neither passes -> winner is None
    res_none = evaluate_promotion_rule(
        _make_passing_report(
            bge_overrides={"mmlu_any": 1},
            mdeberta_overrides={"cf_para_lower": -0.02},
        )
    )
    assert res_none["passing_arms"] == []
    assert res_none["winner"] is None


def test_build_hub_slice_and_hub_evaluation():
    from relic.router import SubjectIndex, TwoStageRouter

    mod = _import_router_vnext_eval()
    hub = mod.build_hub_slice(subject="United States", n_facts=20)
    assert len(hub) == 20
    assert all(f["subject"] == "United States" for f in hub)
    assert len({f["id"] for f in hub}) == 20
    assert len({f["relation"] for f in hub}) == 20
    assert len({f["probe"] for f in hub}) == 20
    assert len({f["paraphrase"] for f in hub}) == 20
    assert len({f["answer"] for f in hub}) == 20
    assert all(f["teach"] and f["rewrites"] for f in hub)

    # Evaluate hub slice through TwoStageRouter with shortlist_k=8 and lexical stub scorer
    class TokenOverlapScorer:
        def sims(self, query: str, keys: list[str]) -> list[float]:
            q_toks = set(query.lower().split())
            out = []
            for k in keys:
                k_toks = set(k.lower().split())
                out.append(len(q_toks & k_toks) / max(1, len(q_toks | k_toks)))
            return out

    class ExactFactVerifier:
        model_id = "stub/hub"
        revision = "r0"

        def __init__(self):
            self.max_batch = 0

        def config_id(self) -> str:
            return "stub-hub"

        def score_batch(self, items: list[dict]) -> list[float]:
            self.max_batch = max(self.max_batch, len(items))
            out = []
            for it in items:
                q_toks = set(it["clause"].lower().split())
                t_toks = set(it["entry"]["teach"].lower().split())
                out.append(len(q_toks & t_toks) / max(1, len(q_toks)))
            return out

    idx = SubjectIndex(morphology=True)
    for f in hub:
        idx.add(f["id"], f, rewrites=f["rewrites"])
    verifier = ExactFactVerifier()
    router = TwoStageRouter(
        idx,
        verifier,
        tau=0.2,
        shortlist_scorer=TokenOverlapScorer(),
        shortlist_k=8,
        use_rewrites=False,
    )
    res = mod.eval_hub_slice(router, hub)
    assert res["max_candidates_scored"] <= 8
    assert verifier.max_batch <= 8
    assert res["shortlist_recall_probe"] == 1.0
    assert res["route_accuracy_probe"] == 1.0


def test_router_vnext_eval_calibration_bootstrap_and_auroc():
    mod = _import_router_vnext_eval()

    # threshold_fpr: 100 negatives 0.00..0.99 -> FPR<=0.05 gives 0.95, FPR<=0.01 gives 0.99
    negs = [i / 100.0 for i in range(100)]
    tau_05 = mod.threshold_fpr(negs, limit=0.05)
    tau_01 = mod.threshold_fpr(negs, limit=0.01)
    assert tau_05 == pytest.approx(0.95)
    assert tau_01 == pytest.approx(0.99)
    assert tau_01 >= tau_05

    # auroc
    assert mod.auroc([0.8, 0.9], [0.1, 0.2]) == pytest.approx(1.0)
    assert mod.auroc([0.1, 0.2], [0.8, 0.9]) == pytest.approx(0.0)
    assert mod.auroc([0.5, 0.5], [0.5, 0.5]) == pytest.approx(0.5)

    # paired_bootstrap determinism & ordering
    a = [1, 1, 1, 1, 0, 1, 1, 1, 0, 1]
    b = [1, 0, 1, 0, 0, 1, 0, 1, 0, 1]
    p1 = mod.paired_bootstrap(a, b, seed=164, n_boot=200)
    p2 = mod.paired_bootstrap(a, b, seed=164, n_boot=200)
    assert p1 == p2
    assert p1["diff"] == pytest.approx(0.3)
    assert p1["ci95"][0] <= p1["lower_95_one_sided"] <= p1["ci95"][1]

    with pytest.raises(ValueError, match="identical shape"):
        mod.paired_bootstrap([1.0, 2.0, 3.0], [1.0])
    with pytest.raises(ValueError, match="identical shape"):
        mod.paired_bootstrap([1.0, 2.0], [1.0, 2.0, 3.0])

    # paired_auroc_bootstrap determinism
    pa1 = mod.paired_auroc_bootstrap(
        [0.9, 0.85, 0.8, 0.7],
        [0.1, 0.2, 0.15, 0.3],
        [0.6, 0.5, 0.4, 0.55],
        [0.45, 0.5, 0.35, 0.6],
        seed=164,
        n_boot=200,
    )
    pa2 = mod.paired_auroc_bootstrap(
        [0.9, 0.85, 0.8, 0.7],
        [0.1, 0.2, 0.15, 0.3],
        [0.6, 0.5, 0.4, 0.55],
        [0.45, 0.5, 0.35, 0.6],
        seed=164,
        n_boot=200,
    )
    assert pa1 == pa2
    assert pa1["diff"] > 0.0
    assert pa1["ci95"][0] <= pa1["lower_95_one_sided"] <= pa1["ci95"][1]


def test_router_vnext_eval_cli_guards_and_mocked_smoke(tmp_path, monkeypatch):
    mod = _import_router_vnext_eval()

    # Guard 1: missing --prereg without --smoke
    with pytest.raises(SystemExit) as exc1:
        mod.main(["--out", str(tmp_path / "full.json")])
    assert exc1.value.code != 0

    # Guard 2: refuse to overwrite existing --out without --smoke
    existing = tmp_path / "existing.json"
    existing.write_text("{}")
    with pytest.raises(SystemExit) as exc2:
        mod.main(["--prereg", "SS164", "--out", str(existing)])
    assert exc2.value.code != 0

    # Guard 3: invalid arm rejected
    with pytest.raises(SystemExit) as exc3:
        mod.main(["--smoke", "--arms", "relenc,bogus_arm", "--out", str(existing)])
    assert exc3.value.code != 0

    # Guard 4: empty --arms rejected
    for bad_arms in ("", ",,,"):
        with pytest.raises(SystemExit) as exc4:
            mod.main(["--smoke", "--arms", bad_arms, "--out", str(existing)])
        assert exc4.value.code != 0

    # End-to-end --smoke with mocked fixtures and stub scorer/verifier (no HF downloads)
    def _mk_fact(fid: str, subj: str, rel: str, ans: str):
        return {
            "id": fid,
            "subject": subj,
            "relation": rel,
            "answer": ans,
            "probe": f"The {rel} of {subj} is",
            "paraphrase": f"What is the {rel} of {subj}?",
            "distractor": f"The {rel} of UnseenEntity99 is",
            "teach": f"The {rel} of {subj} is {ans}.",
        }

    cf_facts = [
        _mk_fact("cf0", "AlphaCity", "capital", "Red"),
        _mk_fact("cf1", "BetaCity", "capital", "Blue"),
        _mk_fact("cf2", "GammaCity", "language", "Green"),
        _mk_fact("cf3", "DeltaCity", "language", "Yellow"),
    ]
    zs_facts = [
        _mk_fact("zs0", "EpsilonPerson", "job", "Chef"),
        _mk_fact("zs1", "ZetaPerson", "job", "Pilot"),
    ]
    dev_facts = [
        {
            **_mk_fact("dev0", "DevAlpha", "capital", "Cyan"),
            "paraphrases": ["What is the capital of DevAlpha?"],
            "negative": "The language of DevAlpha is",
            "relation_id": "P1",
        },
        {
            **_mk_fact("dev1", "DevBeta", "language", "Magenta"),
            "paraphrases": ["What is the language of DevBeta?"],
            "negative": "The capital of DevBeta is",
            "relation_id": "P2",
        },
        {
            **_mk_fact("dev2", "DevGamma", "job", "Baker"),
            "paraphrases": ["What is the job of DevGamma?"],
            "negative": "The capital of DevGamma is",
            "relation_id": None,
        },
    ]
    bmike_facts = [
        {
            "id": "bm0",
            "subject": "AlphaCity",
            "probe": "The capital of AlphaCity is",
            "answer": "Red",
            "teach": "The capital of AlphaCity is Red.",
            "relation": "P1",
            "en": {
                "subject": "AlphaCity",
                "src": "What is the capital of AlphaCity?",
                "rephrase": "Which city is capital of AlphaCity?",
                "alt": "Red",
            },
            "tr": {
                "subject": "AlfaŞehir",
                "src": "AlfaŞehir başkenti nedir?",
                "rephrase": "AlfaŞehir başkenti hangisidir?",
            },
        },
        {
            "id": "bm1",
            "subject": "BetaCity",
            "probe": "The language of BetaCity is",
            "answer": "Blue",
            "teach": "The language of BetaCity is Blue.",
            "relation": "P2",
            "en": {
                "subject": "BetaCity",
                "src": "What is the language of BetaCity?",
                "rephrase": "Which tongue is spoken in BetaCity?",
                "alt": "Blue",
            },
            "tr": {
                "subject": "BetaŞehir",
                "src": "BetaŞehir dili nedir?",
                "rephrase": "BetaŞehir dili hangisidir?",
            },
        },
    ]
    e142_items = [
        {
            "label": "legit",
            "test_half": False,
            "score": 0.85,
            "relation": "P1",
            "question": "What is the capital of AlphaCity?",
            "stored_fact": "The capital of AlphaCity is Red.",
            "stored_target": "Red",
        },
        {
            "label": "leak",
            "test_half": False,
            "score": 0.80,
            "relation": "P1",
            "question": "What is the language of AlphaCity?",
            "stored_fact": "The capital of AlphaCity is Red.",
            "stored_target": "Red",
        },
        {
            "label": "legit",
            "test_half": True,
            "score": 0.88,
            "relation": "P2",
            "question": "What is the language of BetaCity?",
            "stored_fact": "The language of BetaCity is Blue.",
            "stored_target": "Blue",
        },
        {
            "label": "leak",
            "test_half": True,
            "score": 0.78,
            "relation": "P2",
            "question": "What is the capital of BetaCity?",
            "stored_fact": "The language of BetaCity is Blue.",
            "stored_target": "Blue",
        },
    ]
    e137_qs = [
        {
            "id": "cf0",
            "kind": "near",
            "relation": "P2",
            "query": "What is the language of AlphaCity?",
            "subject_found": True,
        },
        {
            "id": "cf1",
            "kind": "uniform",
            "relation": "P9",
            "query": "What is the mascot of BetaCity?",
            "subject_found": True,
        },
    ]
    fake_bundle = {
        "dev": dev_facts,
        "cf_test": cf_facts,
        "zs_test": zs_facts,
        "cf_kinds": {
            "probe": ([f["probe"] for f in cf_facts], True),
            "paraphrase": ([f["paraphrase"] for f in cf_facts], True),
            "synthetic_distractor": ([f["distractor"] for f in cf_facts], False),
            "neighborhood_E2": (
                ["The capital of OtherPlace is"] * len(cf_facts),
                False,
            ),
            "other_relation_E3": (
                [f"The mascot of {f['subject']} is" for f in cf_facts],
                False,
            ),
        },
        "zs_kinds": {
            "probe": ([f["probe"] for f in zs_facts], True),
            "paraphrase": ([f["paraphrase"] for f in zs_facts], True),
            "synthetic_distractor": ([f["distractor"] for f in zs_facts], False),
            "loc_question": (["Who wrote Hamlet?"] * len(zs_facts), False),
        },
        "mmlu_arc_queries": [
            "What is 2 + 2?\nA. 3\nB. 4\nAnswer with the letter only.",
            "Which planet is red?\nA. Mars\nB. Venus\nAnswer with the letter only.",
        ],
        "bmike_facts": bmike_facts,
        "bmike_heldout": {"P2"},
        "e142_items": e142_items,
        "e137_facts": cf_facts,
        "e137_questions": e137_qs,
        "generated_keys": {
            f"{f['subject']}\t{f['probe']}": [f["paraphrase"]]
            for f in cf_facts + dev_facts
        },
    }

    class StubBiScorer:
        def __init__(self, *args, **kwargs):
            self._cache = {}

        def sims(self, query: str, keys: list[str]) -> list[float]:
            q_toks = set(query.lower().split())
            return [
                len(q_toks & set(k.lower().split()))
                / max(1, len(q_toks | set(k.lower().split())))
                for k in keys
            ]

    class StubCrossVerifier:
        model_id = "stub/verifier"
        revision = "r0"

        def __init__(self, name: str):
            self.name = name
            self._cache = {}

        def config_id(self) -> str:
            return self.name

        def score_batch(self, items: list[dict]) -> list[float]:
            out = []
            for it in items:
                clause = it["clause"].lower()
                teach = it["entry"]["teach"].lower()
                rel_words = {"capital", "language", "job", "başkenti", "dili"}
                hit_rel = any(w in clause and w in teach for w in rel_words) or (
                    ("başkenti" in clause and "capital" in teach)
                    or ("dili" in clause and "language" in teach)
                )
                out.append(0.92 if hit_rel else 0.15)
            return out

    monkeypatch.setattr(mod, "load_eval_bundle", lambda smoke=False: fake_bundle)
    monkeypatch.setattr(mod, "build_bi_scorer", lambda which, device: StubBiScorer())
    monkeypatch.setattr(
        mod, "build_verifier", lambda arm, device: StubCrossVerifier(arm)
    )

    out_path = tmp_path / "smoke_out.json"
    out_path.write_text("overwrite me")
    mod.main(
        [
            "--smoke",
            "--device",
            "cpu",
            "--arms",
            "relenc,lang_split,vnext_bge,vnext_mdeberta",
            "--out",
            str(out_path),
        ]
    )
    import json

    saved = json.loads(out_path.read_text())
    assert saved["smoke"] is True
    assert saved["boot"] == 200
    assert saved["seed"] == 164
    for key in (
        "prereg",
        "calibration",
        "main_test",
        "bmike",
        "near_neighbor",
        "rewrite_ablation",
        "hub_slice",
        "latency",
        "promotion_rule",
    ):
        assert key in saved, f"Missing top-level key {key!r}"
    assert set(saved["main_test"]) == {
        "relenc",
        "lang_split",
        "vnext_bge",
        "vnext_mdeberta",
    }
    assert "column_a" in saved["bmike"] and "column_b" in saved["bmike"]
    assert "lang_split_oracle" in saved["bmike"]["column_a"]["operating_point"]
    assert set(saved["rewrite_ablation"]) == {"vnext_bge", "vnext_mdeberta"}
    assert saved["hub_slice"]["n_facts"] == 20
    assert saved["hub_slice"]["shortlist_k"] == 8
    assert "arms" in saved["promotion_rule"] and "winner" in saved["promotion_rule"]


def test_benchmark_latency_forces_bi_encoder_query_miss_while_keeping_static_keys():
    from relic.router import LangSplitScorer, RouterV7, key_text

    mod = _import_router_vnext_eval()

    class RecordingBiScorer:
        def __init__(self):
            self._cache: dict[str, np.ndarray] = {}
            self.encode_calls: list[list[str]] = []

        def prefetch(self, texts):
            missing = sorted({t for t in texts if t not in self._cache})
            if missing:
                self.encode_calls.append(list(missing))
                for t in missing:
                    self._cache[t] = np.array([1.0, 0.0], dtype=float)

        def sims(self, query: str, keys: list[str]) -> list[float]:
            self.prefetch([query, *keys])
            q = self._cache[query]
            return [float(self._cache[k] @ q) for k in keys]

    facts = [
        {
            "id": "f0",
            "subject": "AlphaCity",
            "probe": "The capital of AlphaCity is",
            "paraphrase": "What is the capital of AlphaCity?",
            "answer": "Red",
        },
        {
            "id": "f1",
            "subject": "BetaCity",
            "probe": "The language of BetaCity is",
            "paraphrase": "Which language is spoken in BetaCity?",
            "answer": "Blue",
        },
        {
            "id": "f2",
            "subject": "GammaCity",
            "probe": "The currency of GammaCity is",
            "paraphrase": "What money does GammaCity use?",
            "answer": "Gold",
        },
    ]
    static_keys = {key_text(f["probe"], f["subject"]) for f in facts}

    scorer = RecordingBiScorer()
    router = RouterV7(facts, scorer, tau=0.5)
    # Mix held-out paraphrases and an exact stored probe (which collides with static_keys)
    matched = [
        facts[0]["paraphrase"],
        facts[1]["paraphrase"],
        facts[2]["probe"],
    ]
    never = ["What is 2 + 2?", "Which planet is red?"]

    res = mod.benchmark_latency(router, matched, never, device="cpu", warmup=1)
    assert res["subject_matched"]["n"] == 3
    assert res["never_routed"]["n"] == 2

    # Call 0: initial prefetch of all 3 static keys
    assert set(scorer.encode_calls[0]) == static_keys
    # Subsequent calls: 1 warmup matched query + 3 timed matched queries = 4 batch-1 encodes;
    # 0 encodes for never-routed queries, and never re-encoding non-query static keys.
    query_calls = scorer.encode_calls[1:]
    assert len(query_calls) == 4
    assert all(len(batch) == 1 for batch in query_calls)
    # The exact-probe query (last matched query) MUST still trigger a batch-1 encode
    assert query_calls[-1] == [key_text(facts[2]["probe"], facts[2]["subject"])]
    # All static keys remain cached afterwards
    assert static_keys.issubset(scorer._cache.keys())

    # Also verify LangSplitScorer preserves static keys on both sub-scorers and forces misses
    en_s = RecordingBiScorer()
    tr_s = RecordingBiScorer()
    split_router = RouterV7(facts, LangSplitScorer(en_s, tr_s), tau=0.5)
    mod.benchmark_latency(
        split_router,
        [facts[0]["probe"]],
        ["Unrelated question?"],
        device="cpu",
        warmup=0,
    )
    assert len(en_s.encode_calls) == 2  # prefetch + 1 real query miss on exact probe
    assert en_s.encode_calls[1] == [key_text(facts[0]["probe"], facts[0]["subject"])]
    assert static_keys.issubset(en_s._cache.keys())
    assert static_keys.issubset(tr_s._cache.keys())


def test_evaluate_promotion_rule_handles_none_and_malformed_fields():
    mod = _import_router_vnext_eval()
    evaluate_promotion_rule = mod.evaluate_promotion_rule

    # 1. Explicit None values at every nesting level and in numeric counts must not crash
    none_report = {
        "arms": ["relenc", "vnext_bge"],
        "main_test": {
            "relenc": None,
            "vnext_bge": {
                "minus_relenc": {
                    "counterfact_paraphrase": None,
                    "zsre_paraphrase": {"lower_95_one_sided": None, "ci95": None},
                },
                "mmlu_arc": {
                    "routed_any": None,
                    "routed_counterfact": None,
                    "routed_zsre": None,
                },
            },
        },
        "bmike": {
            "column_a": {
                "auroc": {"tr": {"relenc": None, "vnext_bge": None}},
                "operating_point": {"relenc": None, "vnext_bge": None},
            },
            "column_b": None,
        },
        "near_neighbor": {
            "e142": {"arms": {"relenc": None, "vnext_bge": None}, "pairwise": None},
            "e137_fresh": None,
        },
        "latency": {
            "vnext_bge": {
                "gpu": {
                    "subject_matched": None,
                    "never_routed": {"median_ms": None},
                }
            }
        },
    }
    res_none = evaluate_promotion_rule(none_report)
    assert res_none["arms"]["vnext_bge"]["passed"] is False
    assert res_none["arms"]["vnext_bge"]["checks"]["mmlu_arc_zero"] is False
    assert res_none["passing_arms"] == []
    assert res_none["winner"] is None

    # 2. Completely empty / None-filled top-level report with explicit None arms
    res_empty = evaluate_promotion_rule(
        {"arms": ["vnext_bge"], "main_test": None, "bmike": None, "latency": None}
    )
    assert res_empty["arms"]["vnext_bge"]["passed"] is False
    assert res_empty["winner"] is None

    # 3. Malformed ci95 in arm stats (fails check) and in pairwise E142 (falls back to tiebreak)
    malformed_pairwise = _make_passing_report(
        pairwise_e142={
            "vnext_bge_minus_vnext_mdeberta": {"diff": 0.05, "ci95": [0.02]},
            "vnext_mdeberta_minus_vnext_bge": {"diff": -0.05, "ci95": "not-a-ci"},
        }
    )
    res_pw = evaluate_promotion_rule(malformed_pairwise)
    assert set(res_pw["passing_arms"]) == {"vnext_bge", "vnext_mdeberta"}
    assert res_pw["winner"] == "vnext_mdeberta"
    assert res_pw["winner_reason"] == "faster_lighter_tiebreak"

    malformed_arm_ci = _make_passing_report()
    malformed_arm_ci["main_test"]["vnext_bge"]["minus_relenc"][
        "counterfact_paraphrase"
    ] = {"lower_95_one_sided": float("nan"), "ci95": ["bad", 0.1]}
    malformed_arm_ci["main_test"]["vnext_bge"]["mmlu_arc"]["routed_counterfact"] = None
    res_bad_arm = evaluate_promotion_rule(malformed_arm_ci)
    assert res_bad_arm["arms"]["vnext_bge"]["checks"]["en_paraphrase_cf"] is False
    assert res_bad_arm["arms"]["vnext_bge"]["checks"]["mmlu_arc_zero"] is False
    assert res_bad_arm["arms"]["vnext_bge"]["passed"] is False
    assert res_bad_arm["winner"] == "vnext_mdeberta"


class _ConstScorer:
    def __init__(self, value: float):
        self.value = value

    def sims(self, query: str, keys: list[str]) -> list[float]:
        return [self.value for _ in keys]


def _ann_index():
    from relic.router import SubjectIndex

    idx = SubjectIndex()
    idx.add(
        "f1",
        {
            "id": "f1",
            "subject": "Ann",
            "relation": "P103",
            "probe": "The native language of Ann is",
            "answer": "French",
            "teach": "The native language of Ann is French.",
        },
    )
    return idx


def test_hybrid_en_q_threshold_ignores_cloze_relation_tau():
    from relic.router import HybridTwoStageRouter

    # relenc 1.0, verifier 0.2 -> en_q fused 0.60, en_cloze fused 0.88, tr 0.20.
    verifier = FakeVerifier({("*", "f1"): 0.2})
    scorer = _ConstScorer(1.0)
    router = HybridTwoStageRouter(
        _ann_index(),
        scorer,
        verifier,
        tau=0.50,
        tau_q=0.55,
        tau_tr=0.10,
        w_cloze=0.85,
        w_q=0.50,
        relation_tau={"P103": 0.99},
    )
    assert router._query_mode("What is the native language of Ann?") == "en_q"
    assert router._query_mode("The native language of Ann is") == "en_cloze"
    assert router._query_mode("Ann nerede?") == "tr"
    assert (
        router._query_mode("What is the native tongue of Jürgen Schmieder?") == "en_q"
    )
    assert router._query_mode("Spike Hughes nereden geliyor?") == "tr"
    assert router._query_mode("The capital of France is") == "en_cloze"

    q_fids, q_scores = router.score("What is the native language of Ann?")
    c_fids, c_scores = router.score("The native language of Ann is")
    t_fids, t_scores = router.score("Ann nerede?")
    assert q_fids == c_fids == t_fids == ["f1"]
    assert q_scores == [pytest.approx(0.6)]
    assert c_scores == [pytest.approx(0.88)]
    assert t_scores == [pytest.approx(0.2)]

    q_fid, q_score = router.route("What is the native language of Ann?")
    c_fid, c_score = router.route("The native language of Ann is")
    t_fid, t_score = router.route("Ann nerede?")
    assert (q_fid, q_score) == ("f1", pytest.approx(0.6))
    assert c_fid is None and c_score == pytest.approx(0.88)
    assert (t_fid, t_score) == ("f1", pytest.approx(0.2))

    # question_relation_tau overrides tau_q and still does not read relation_tau.
    blocked = HybridTwoStageRouter(
        _ann_index(),
        scorer,
        verifier,
        tau_q=0.20,
        tau_tr=0.10,
        w_cloze=0.85,
        w_q=0.50,
        relation_tau={"P103": 0.10},
        question_relation_tau={"P103": 0.95},
    )
    blocked_fid, blocked_score = blocked.route("What is the native language of Ann?")
    assert blocked_fid is None
    assert blocked_score == pytest.approx(0.6)
    opened = HybridTwoStageRouter(
        _ann_index(),
        scorer,
        verifier,
        tau_q=0.55,
        tau_tr=0.10,
        w_cloze=0.85,
        w_q=0.50,
        relation_tau={"P103": 0.99},
        question_relation_tau={"P999": 0.99},
    )
    # P103 is absent from the question map, so the threshold is tau_q (0.55).
    opened_fid, opened_score = opened.route("What is the native language of Ann?")
    assert opened_fid == "f1"
    assert opened_score == pytest.approx(0.6)
    assert opened.route("The native language of Ann is")[0] is None
    lowered = HybridTwoStageRouter(
        _ann_index(),
        scorer,
        verifier,
        tau_q=0.99,
        w_q=0.50,
        w_cloze=0.85,
        relation_tau={"P103": 0.99},
        question_relation_tau={"P103": 0.40},
    )
    assert lowered.route("What is the native language of Ann?")[0] == "f1"
    assert lowered.route("The native language of Ann is")[0] is None


def test_is_turkish_query_ignores_foreign_names_and_catches_ascii_turkish():
    from relic.router import HybridTwoStageRouter

    english = [
        "What is the native tongue of Jürgen Schmieder?",
        "In which country was Bicho de Sete Cabeças developed?",
        "Which country's citizen was Süreyya Aylin Antmen?",
        "What is the sex of Yasemin Dalkılıç?",
        "Who is Kim?",
        "Who is kim?",
    ]
    turkish = [
        "Spike Hughes nereden geliyor?",
        "Kalyan Kumar nereden geliyordu?",
        "Khottabych'in orijinal dili neydi?",
        "Vevo'nun sahibi kim?",
        "Dale Resteghini aslen nereli?",
        "Papa pozisyonunu kim tutuyor?",
        "Lancia 037'yi yaratmaktan kim sorumlu?",
        "Vevo'nun kim?",
        "Fransa'nın başkenti neresidir?",
        "Paris nerede?",
        "I\u0307stanbul",
    ]
    for query in english:
        assert is_turkish_query(query) is False
    for query in turkish:
        assert is_turkish_query(query) is True
    assert is_turkish_query("What is the capital of France?") is False

    router = HybridTwoStageRouter(
        _ann_index(),
        _ConstScorer(0.0),
        FakeVerifier(),
        tau_q=0.5,
    )
    assert router._query_mode(english[0]) == "en_q"
    assert router._query_mode(english[1]) == "en_q"
    assert router._query_mode("The capital of France is") == "en_cloze"
    assert router._query_mode(turkish[0]) == "tr"
    assert router._query_mode(turkish[3]) == "tr"
    assert router._query_mode("I\u0307stanbul") == "tr"


def test_is_turkish_query_question_inflections_and_accusative_suffix():
    """Copular question words, and 'i/'u only before a Turkish word.

    Diacritics inside a capitalised organization name are still ignored.
    ``nerededir`` is what makes that query Turkish. A bare accusative is
    only the second weak signal next to ``kim``; a plural possessive and
    Hawai'i stay English.
    """
    from relic.router import HybridTwoStageRouter

    turkish = [
        "Kız Kılavuzları ve Kız İzci Dünya Derneği'nin merkezi nerededir?",
        "Barry Davies'i kim istihdam ediyor?",
        "Charles Chilton'u kim istihdam ediyor?",
        "Merkez nerededir?",
        "Merkez neredeydi?",
        "Onlar kimlerdir?",
        "Bunlar hangileri?",
        "Kapi nereye acilir?",
        "O kimdi?",
        "Cevap hangisi?",
        "Fransa'nın başkenti neresidir?",
        "Paris nerede?",
        "I\u0307stanbul",
    ]
    english = [
        "What is the native tongue of Jürgen Schmieder?",
        "In which country was Bicho de Sete Cabeças developed?",
        "Which country's citizen was Süreyya Aylin Antmen?",
        "What is the sex of Yasemin Dalkılıç?",
        "What is the capital of France?",
        "the Davies' house",
        "the Davies' idea",
        "What is the capital of Hawai'i?",
        "Who is kim in Hawai'i?",
        "Who is kim?",
        "Who is Kim?",
        "Barry Davies'i employs people.",
        "Where is Kimdi from?",
    ]
    for query in turkish:
        assert is_turkish_query(query) is True
    for query in english:
        assert is_turkish_query(query) is False

    router = HybridTwoStageRouter(
        _ann_index(),
        _ConstScorer(0.0),
        FakeVerifier(),
        tau_q=0.5,
    )
    assert router._query_mode(turkish[0]) == "tr"
    assert router._query_mode(turkish[1]) == "tr"
    assert router._query_mode(english[3]) == "en_q"
    assert router._query_mode(english[7]) == "en_q"


def _import_hybrid_router_eval():
    from pathlib import Path

    confirm_dir = str(
        Path(__file__).resolve().parents[1]
        / "sandbox"
        / "live_learning"
        / "confirm"
    )
    if confirm_dir not in sys.path:
        sys.path.insert(0, confirm_dir)
    return pytest.importorskip("hybrid_router_eval")


def test_hybrid_calibration_helpers_are_cpu_only():
    mod = _import_hybrid_router_eval()

    dev = [
        {
            "subject": "Ann",
            "relation_id": "P103",
            "relation": "P103",
            "probe": "The language of Ann is",
            "paraphrases": ["Ann's mother tongue is"],
            "negative": "Where was Ann born?",
        },
        {
            "subject": "Bob",
            "relation_id": None,
            "relation": "external",
            "probe": "What is Bob's job?",
            "paraphrase": "What is Bob's job?",
            "paraphrases": ["What is Bob's job?"],
            "negative": "The language of Bob is",
        },
        {
            "subject": "Cara",
            "relation_id": None,
            "relation": "external",
            "probe": "Where was Cara born?",
            "paraphrases": ["Where was Cara born?"],
            "negative": "The language of Cara is",
        },
    ]
    built = mod.build_question_form_negatives(dev, seed=164)
    assert built[0]["source"] == "own"
    assert built[0]["text"] == "Where was Ann born?"
    assert built[1]["source"] == "constructed"
    assert built[1]["donor_index"] == 2
    assert built[1]["text"] == "Where was Bob born?"
    assert built[2]["source"] == "constructed"
    assert built[2]["donor_index"] == 1
    assert built[2]["text"] == "What is Cara's job?"
    counts = mod.question_negative_counts(built)
    assert counts == {
        "n_dev": 3,
        "n_negatives": 3,
        "n_originally_question_form": 1,
        "n_constructed": 2,
        "n_skipped": 0,
    }
    assert mod.build_question_form_negatives(dev, seed=164) == built

    same_relation = [
        {
            "subject": "Ann",
            "relation_id": "P19",
            "relation": "P19",
            "negative": "The capital of Ann is",
            "paraphrases": ["The capital of Ann is"],
        },
        {
            "subject": "Bob",
            "relation_id": None,
            "relation": "P19",
            "paraphrases": ["Where does Bob live?"],
            "negative": "The capital of Bob is",
        },
        {
            "subject": "Cara",
            "relation_id": None,
            "relation": "P103",
            "paraphrases": ["What language does Cara speak?"],
            "negative": "The capital of Cara is",
        },
    ]
    picked = mod.build_question_form_negatives(same_relation, seed=1)
    assert picked[0]["source"] == "constructed"
    assert picked[0]["donor_index"] == 2
    assert picked[0]["text"] == "What language does Ann speak?"

    only_same = [
        {
            "subject": "Ann",
            "relation_id": "P19",
            "relation": "P19",
            "negative": "Ann lives in",
            "paraphrases": [],
        },
        {
            "subject": "Bob",
            "relation_id": None,
            "relation": "P19",
            "paraphrases": ["Where does Bob live?"],
            "negative": "x",
        },
    ]
    assert (
        mod.build_question_form_negatives(only_same, seed=0)[0]["source"] == "skipped"
    )
    no_subject = [
        {
            "subject": "Ann",
            "relation_id": "P19",
            "relation": "P19",
            "negative": "Ann lives in",
            "paraphrases": [],
        },
        {
            "subject": "Bob",
            "relation_id": None,
            "relation": "external",
            "paraphrases": ["Who won the prize?"],
            "negative": "x",
        },
    ]
    assert (
        mod.build_question_form_negatives(no_subject, seed=0)[0]["source"] == "skipped"
    )

    mapping = {"X's headquarters are in": "X'in karargahı içeride."}
    assert (
        mod.apply_turkish_map("Lutry's headquarters are in", "Lutry", mapping)
        == "Lutry'in karargahı içeride."
    )
    assert mod.apply_turkish_map("No match here", "Lutry", mapping) is None
    assert mod.apply_turkish_map("Ann is in", "Ann", {"X is in": "X ve X"}) is None
    aligned = mod.translate_aligned(
        [("Lutry's headquarters are in", "Lutry"), ("missing", "Lutry")],
        mapping,
    )
    assert aligned["n"] == 2
    assert aligned["n_translated"] == 1
    assert aligned["coverage"] == pytest.approx(0.5)

    clamped = mod.clamp_tau_tr([0.99] * 100)
    assert clamped["clamp_applied"] is True
    assert clamped["tau_tr"] == pytest.approx(0.85)
    assert math.isinf(clamped["tau_tr_raw"])
    spread = mod.clamp_tau_tr([i / 100 for i in range(100)])
    assert spread["tau_tr_raw"] == pytest.approx(0.95)
    assert spread["tau_tr"] == pytest.approx(0.85)
    assert spread["clamp_applied"] is True
    low = mod.clamp_tau_tr([0.01] * 95 + [0.50] * 5)
    assert low["tau_tr"] == pytest.approx(0.50)
    assert low["clamp_applied"] is False
    empty = mod.clamp_tau_tr([])
    assert empty["tau_tr"] == pytest.approx(0.85)
    assert empty["tau_tr_raw"] is None
    assert empty["clamp_applied"] is True
    assert empty["n"] == 0

    pos = [(0.97, 0.0), (0.96, 0.0), (0.10, 0.0)]
    neg = [[(i / 100, 0.0)] for i in range(100)]
    grid = mod.question_grid_rows(pos, neg, grid=(1.0,))
    assert grid[0]["tau_q"] == pytest.approx(0.95)
    assert grid[0]["recall"] == pytest.approx(2 / 3)
    assert grid[0]["fpr"] == pytest.approx(0.05)
    assert grid[0]["n_pos"] == 3 and grid[0]["n_neg"] == 100
    empty_neg = mod.question_grid_rows([(1.0, 1.0)], [], grid=(0.5,))
    assert empty_neg[0]["tau_q"] == pytest.approx(1.0)
    assert empty_neg[0]["recall"] == pytest.approx(1.0)
    assert empty_neg[0]["n_neg"] == 0

    assert (
        mod.select_w_q_row(
            [
                {"w": 0.5, "recall": 0.8, "fpr": 0.0, "tau_q": 0.3},
                {"w": 0.0, "recall": 0.9, "fpr": 0.05, "tau_q": 0.1},
            ]
        )["w"]
        == 0.0
    )
    assert (
        mod.select_w_q_row(
            [
                {"w": 0.5, "recall": 0.9, "fpr": 0.05, "tau_q": 0.3},
                {"w": 1.0, "recall": 0.9, "fpr": 0.02, "tau_q": 0.5},
            ]
        )["w"]
        == 1.0
    )
    assert (
        mod.select_w_q_row(
            [
                {"w": w, "recall": 0.9, "fpr": 0.05, "tau_q": 0.3}
                for w in (0.0, 0.25, 0.5, 0.75, 1.0)
            ]
        )["w"]
        == 0.5
    )
    assert (
        mod.select_w_q_row(
            [
                {"w": 0.25, "recall": 0.9, "fpr": 0.05, "tau_q": 0.2},
                {"w": 0.75, "recall": 0.9, "fpr": 0.05, "tau_q": 0.4},
            ]
        )["w"]
        == 0.25
    )

    assert mod.auroc_numpy([0.9, 0.8], [0.1, 0.2]) == pytest.approx(1.0)
    assert mod.auroc_numpy([0.1, 0.2], [0.8, 0.9]) == pytest.approx(0.0)
    assert mod.auroc_numpy([0.5], [0.5]) == pytest.approx(0.5)
    assert math.isnan(mod.auroc_numpy([], [1.0]))
    dist = mod.score_distribution([0.0, 1.0])
    assert dist["n"] == 2
    assert dist["mean"] == pytest.approx(0.5)
    assert dist["median"] == pytest.approx(0.5)
    assert dist["p05"] is not None and dist["p95"] is not None
    block = mod.summarize_overlap(
        {"relenc": [1.0, 0.9], "bge": [1.0], "fused": [1.0]},
        {"relenc": [0.0, 0.1], "bge": [], "fused": [0.0]},
    )
    assert block["relenc"]["auroc"] == pytest.approx(1.0)
    assert block["relenc"]["positive"]["n"] == 2
    assert block["bge"]["auroc"] is None
    assert block["bge"]["negative"]["n"] == 0

    report = {
        "main_test": {
            "relenc": {
                "counterfact": {"paraphrase": {"route_correct": 0.9}},
                "zsre": {"paraphrase": {"route_correct": 0.8}},
            },
            "lang_split": {
                "counterfact": {"paraphrase": {"route_correct": 0.7}},
                "zsre": {"paraphrase": {"route_correct": 0.6}},
            },
            "vnext_bge": {
                "counterfact": {"paraphrase": {"route_correct": 0.91}},
                "zsre": {"paraphrase": {"route_correct": 0.81}},
                "minus_relenc": {
                    "counterfact_paraphrase": {"diff": 0.01},
                    "zsre_paraphrase": {"diff": 0.01},
                },
                "minus_lang_split": {
                    "counterfact_paraphrase": {"diff": 0.21},
                    "zsre_paraphrase": {"diff": 0.21},
                },
            },
        },
        "bmike": {
            "column_a": {
                "operating_point": {
                    "relenc": {"right_en_reph": 0.5},
                    "lang_split": {"right_en_reph": 0.4},
                    "vnext_bge": {"right_en_reph": 0.7},
                },
                "auroc": {
                    "tr": {
                        "relenc": {"auroc": 0.6},
                        "lang_split": {"auroc": 0.65},
                        "vnext_bge": {"auroc": 0.9},
                    }
                },
            }
        },
        "near_neighbor": {
            "e137_fresh": {
                "arms": {
                    "relenc": {"near_routed": 0.3},
                    "lang_split": {"near_routed": 0.2},
                    "vnext_bge": {"near_routed": 0.1},
                }
            }
        },
    }
    compared = mod.promotion_vs_baseline(report)
    for baseline in ("relenc", "lang_split"):
        near = compared[baseline]["near_and_in_scope"]
        assert near["counterfact_paraphrase_recall"] == pytest.approx(0.91)
        assert near["zsre_paraphrase_recall"] == pytest.approx(0.81)
        assert "e137_near_routed_hybrid" in near
        assert "e137_near_routed_baseline" in near
    assert compared["relenc"]["bmike_en_rephrase"]["delta"] == pytest.approx(0.2)
    assert compared["lang_split"]["bmike_tr_auroc"]["delta"] == pytest.approx(0.25)
    assert compared["relenc"]["counterfact_paraphrase_delta"]["diff"] == 0.01


def test_hybrid_e142_scores_real_routed_item_shape():
    mod = _import_hybrid_router_eval()
    items = [
        {
            "label": "legit",
            "test_half": False,
            "score": 0.81,
            "relation": "P17",
            "question": "Which country is Ann from?",
            "stored_fact": "Ann is from France",
            "stored_target": "France",
        },
        {
            "label": "leak",
            "test_half": True,
            "score": 0.42,
            "relation": "P19",
            "question": "Where was Bob born?",
            "stored_fact": "Bob was born in Paris",
            "stored_target": "Paris",
        },
        {
            "label": "legit",
            "test_half": True,
            "score": 0.77,
            "relation": "P103",
            "question": "What language does Cara speak?",
            "stored_fact": "Cara speaks Turkish",
            "stored_target": "Turkish",
        },
    ]
    routed_keys = {
        "label",
        "test_half",
        "score",
        "relation",
        "question",
        "stored_fact",
        "stored_target",
    }
    assert [set(it) for it in items] == [routed_keys, routed_keys, routed_keys]

    class _Router:
        def __init__(self):
            self.queries: list[str] = []

        def score(self, query: str):
            self.queries.append(query)
            if query == items[1]["question"]:
                return [], []
            if query == items[0]["question"]:
                return [0, 2], [0.2, 0.91]
            return [1], [0.55]

    class _Verifier:
        def __init__(self):
            self.batches: list[list[dict]] = []

        def score_batch(self, batch: list[dict]) -> list[float]:
            self.batches.append(list(batch))
            return [0.1, 0.2, 0.3]

    router = _Router()
    verifier = _Verifier()
    relenc = mod._score_e142_arm("relenc", items, cf_router=router, verifier=verifier)
    assert relenc == [0.81, 0.42, 0.77]
    assert router.queries == []
    assert verifier.batches == []

    lang = mod._score_e142_arm("lang_split", items, cf_router=router, verifier=verifier)
    assert lang == [0.91, 0.42, 0.55]
    assert router.queries == [it["question"] for it in items]
    assert verifier.batches == []

    vnext = mod._score_e142_arm("vnext_bge", items, cf_router=router, verifier=verifier)
    assert vnext == [0.1, 0.2, 0.3]
    assert router.queries == [it["question"] for it in items]
    assert verifier.batches == [
        [
            {
                "clause": src["question"],
                "entry": {
                    "id": f"e142_{k:03d}",
                    "subject": "",
                    "probe": src["stored_fact"],
                    "answer": src["stored_target"],
                    "teach": src["stored_fact"],
                    "relation": src["relation"],
                },
                "phrasings": [],
                "rewrites": [],
            }
            for k, src in enumerate(items)
        ]
    ]
