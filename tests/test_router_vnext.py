"""Unit tests for Stage-2 verifiers and LangSplitScorer (Router vNext)."""

from __future__ import annotations

import math
import subprocess
import sys

import numpy as np
import pytest
import sentence_transformers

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

    assert set(VERIFIERS) == {"bge_m3", "mdeberta_nli"}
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

    def __init__(self, scores: dict[tuple[str, str], float] | None = None):
        self.scores = dict(scores or {})
        self.calls = 0
        self.batches: list[list[dict]] = []

    def config_id(self) -> str:
        return "fake-verifier"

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
        )
        assert proc.returncode == 0, proc.stderr
