"""Unit tests for Stage-2 verifiers and LangSplitScorer (Router vNext)."""

from __future__ import annotations

import math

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
