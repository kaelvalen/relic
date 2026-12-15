"""Unit tests for Router vNext upgrades, fast write path, and Adapter vNext primitives."""

from __future__ import annotations

import sys
import types
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")

CONFIRM = Path(__file__).parents[1] / "experiments/sandbox/live_learning/confirm"
sys.path.insert(0, str(CONFIRM))
sys.path.insert(0, str(CONFIRM.parent / "text"))

import relic.adapters as adapters  # noqa: E402
from relic.adapter_vnext import (  # noqa: E402
    ActivationGate,
    ConformalKappa,
    attach_gate_hooks,
    calibrate_gate,
    down_proj_spec,
    estimate_int8_bytes,
    fisher_penalty,
    gate_from_dict,
    gate_to_dict,
    klod_loss,
    parse_diverse_rewrites,
    select_subject_negatives,
    train_adapter_vnext,
)
from relic.adapters import int8_delta, unpack_delta  # noqa: E402
from relic.ledger import DeltaStore, Ledger  # noqa: E402
from relic.router import (  # noqa: E402
    QwenRerankerVerifier,
    SubjectIndex,
    resolve_reference_independent,
)
from relic.router_index import strip_turkish_suffix, usable_short_acronyms  # noqa: E402
from relic.verifier import VERIFIERS  # noqa: E402
from test_ledger import TableScorer, fact, make_ledger  # noqa: E402


# ---------------------------------------------------------------------------
# 1. QwenRerankerVerifier & E164 arm registration
# ---------------------------------------------------------------------------
class _StubQwenTokenizer:
    padding_side = "right"
    pad_token_id = 0
    eos_token_id = 0

    def convert_tokens_to_ids(self, word: str) -> int:
        return {"yes": 3, "no": 4}.get(word, -1)

    def __call__(
        self, texts, padding=True, truncation=True, max_length=1024, return_tensors="pt"
    ):
        ids = torch.tensor(
            [[1, 2, 1 if "Paris" in t else 2] for t in texts], dtype=torch.long
        )
        mask = torch.ones_like(ids)
        return {"input_ids": ids, "attention_mask": mask}


class _StubQwenModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.config = types.SimpleNamespace(_commit_hash="qwen_rev_1")
        self.calls = 0

    def forward(self, input_ids, attention_mask=None):
        self.calls += 1
        bsz, seqlen = input_ids.shape
        logits = torch.zeros(bsz, seqlen, 8)
        for i in range(bsz):
            if int(input_ids[i, -1]) == 1:
                logits[i, -1, 3] = 4.0  # yes
                logits[i, -1, 4] = -1.0  # no
            else:
                logits[i, -1, 3] = -2.0
                logits[i, -1, 4] = 3.0
        return types.SimpleNamespace(logits=logits)


def test_qwen_reranker_verifier_scores_caches_and_hashes():
    assert "qwen3_reranker" in VERIFIERS
    tok = _StubQwenTokenizer()
    mod = _StubQwenModel()
    v = QwenRerankerVerifier(device="cpu", fp16=False, _model=mod, _tokenizer=tok)
    assert tok.padding_side == "left"
    assert v.revision == "qwen_rev_1"
    cid = v.config_id()
    assert "qwen_reranker" in cid and "qwen_rev_1" in cid

    items = [
        {
            "clause": "What is the capital of France?",
            "entry": fact("f1", "France", "The capital of France is", "Paris"),
        },
        {
            "clause": "What is the currency of France?",
            "entry": fact("f2", "France", "The currency of France is", "Euro"),
        },
    ]
    scores = v.score_batch(items)
    assert len(scores) == 2
    assert scores[0] > 0.99 and scores[1] < 0.01
    assert mod.calls == 1
    # Second call hits pair cache
    assert v.score_batch(items) == scores
    assert mod.calls == 1


def test_router_vnext_eval_registers_vnext_qwen3():
    import router_vnext_eval

    assert "vnext_qwen3" in router_vnext_eval.ARMS
    assert router_vnext_eval.VNEXT_VERIFIERS["vnext_qwen3"] == "qwen3_reranker"


# ---------------------------------------------------------------------------
# 2. SubjectIndex Turkish consonant softening & short uppercase acronyms
# ---------------------------------------------------------------------------
def test_turkish_consonant_softening_and_english_safety():
    assert "burak" in strip_turkish_suffix("burağin")
    assert "irak" in strip_turkish_suffix("irağa")
    assert "zonguldak" in strip_turkish_suffix("zonguldağa")
    assert "mehmet" in strip_turkish_suffix("mehmedi")
    assert "isveç" in strip_turkish_suffix("isvece")
    assert "sinop" in strip_turkish_suffix("sinoba")
    # 4-char English safety: "trade" must NOT harden "trad" -> "trat"
    assert "trat" not in strip_turkish_suffix("trade")

    idx = SubjectIndex(morphology=True)
    idx.add("f1", fact("f1", "Burak", "Burak was born in", "Ankara"))
    idx.add("f2", fact("f2", "Mehmet", "Mehmet works as", "Doctor"))
    idx.add("f3", fact("f3", "Trat", "Trat is in", "Thailand"))

    fids, _ = idx.candidates("Burağın doğum yeri neresidir?")
    assert fids == ["f1"]
    fids, _ = idx.candidates("Mehmedi kim tanıyor?")
    assert fids == ["f2"]
    # English word "trade" must not match stored 4-char subject "Trat"
    fids, _ = idx.candidates("Global trade grew last year.")
    assert fids == []


def test_short_uppercase_acronyms_are_case_sensitive_and_removable():
    assert usable_short_acronyms(["IBM", "USA", "us", "a", "Toolong", "2D"]) == [
        "IBM",
        "USA",
        "2D",
    ]
    idx = SubjectIndex(morphology=True)
    entry = {
        **fact("f1", "International Business Machines", "IBM is in", "Armonk"),
        "aliases": ["IBM", "US"],
    }
    idx.add("f1", entry)

    assert idx.candidates("Where is IBM headquartered?")[0] == ["f1"]
    assert idx.candidates("IBM'de kim çalışıyor?")[0] == ["f1"]
    # Lowercase "us" or "ibm" must not match short acronyms
    assert idx.candidates("Tell us about the weather.")[0] == []
    assert idx.candidates("lowercase ibm should not match.")[0] == []

    idx.remove("f1")
    assert idx.candidates("Where is IBM headquartered?")[0] == []
    assert not idx._short_acronyms

    # Legacy parity mode keeps short acronyms disabled
    legacy_idx = SubjectIndex(morphology=False)
    legacy_idx.add("f1", entry)
    assert legacy_idx.candidates("Where is IBM headquartered?")[0] == []


# ---------------------------------------------------------------------------
# 3. Store-independent coreference (Proposition 2 preservation)
# ---------------------------------------------------------------------------
def test_resolve_reference_independent_en_tr_and_ambiguity():
    assert (
        resolve_reference_independent(
            "What is her mother tongue?", ["Tell me about Danielle Darrieux."]
        )
        == "What is Danielle Darrieux's mother tongue?"
    )
    assert (
        resolve_reference_independent(
            "Onun ana dili nedir?", ["Danielle Darrieux hakkında bilgi ver."]
        )
        == "Danielle Darrieux'in ana dili nedir?"
    )
    # Multi-entity history is ambiguous -> abstains regardless of store contents
    ambig_hist = ["Ann and Bob met in Paris."]
    assert (
        resolve_reference_independent("Where was he born?", ambig_hist)
        == "Where was he born?"
    )
    # Query already naming an entity stays unchanged
    assert (
        resolve_reference_independent("Where was Bob born?", ["Tell me about Ann."])
        == "Where was Bob born?"
    )


def test_ledger_store_independent_coref_preserves_proposition_2(tmp_path):
    led = Ledger(
        make_ledger().store,
        TableScorer(),
        0.75,
        0.9,
        store_independent_coref=True,
    )
    d1 = int8_delta({"m.lora_A": {"A": torch.ones(2, 3), "B": torch.ones(3, 2)}})
    led.commit(fact("a", "Ann", "Ann was born in", "Oslo"), d1)
    led.commit(fact("b", "Bob", "Bob was born in", "Rome"), d1)

    # Multi-entity turn does NOT route to Bob when Ann is removed
    hist = ["Ann and Bob met in Paris."]
    q = "Where was he born?"
    resolved_before = resolve_reference_independent(q, hist)
    led.revoke("a")
    resolved_after = resolve_reference_independent(q, hist)
    assert resolved_before == resolved_after == q

    # Roundtrip persistence keeps store_independent_coref and state_hash
    p = tmp_path / "coref.ledger"
    led.save(p)
    loaded = Ledger.from_file(p, make_ledger().store, TableScorer())
    assert loaded.store_independent_coref is True
    assert loaded.state_hash() == led.state_hash()


# ---------------------------------------------------------------------------
# 4. Fast write path: batched logits, cached base canaries, in-place PEFT
# ---------------------------------------------------------------------------
class _MiniLM(torch.nn.Module):
    """Tiny causal LM with Qwen-like layer/module names for CPU PEFT tests."""

    def __init__(self, vocab: int = 32, hidden: int = 16, inter: int = 24):
        super().__init__()
        self.config = types.SimpleNamespace(
            model_type="llama",
            _commit_hash="tinyrev",
            tie_word_embeddings=False,
        )
        self.embed = torch.nn.Embedding(vocab, hidden)
        layer0 = torch.nn.Module()
        layer0.q_proj = torch.nn.Linear(hidden, hidden, bias=False)
        layer0.v_proj = torch.nn.Linear(hidden, hidden, bias=False)
        layer0.down_proj = torch.nn.Linear(inter, hidden, bias=False)
        layer0.up = torch.nn.Linear(hidden, inter, bias=False)
        self.model = torch.nn.Module()
        self.model.layers = torch.nn.ModuleList([layer0])
        self.lm_head = torch.nn.Linear(hidden, vocab, bias=False)

    @property
    def device(self):
        return next(self.parameters()).device

    def prepare_inputs_for_generation(self, input_ids, **kw):
        return {"input_ids": input_ids}

    def forward(
        self,
        input_ids=None,
        attention_mask=None,
        labels=None,
        output_hidden_states=False,
        **kw,
    ):
        h = self.embed(input_ids)
        lyr = self.model.layers[0]
        h = h + lyr.q_proj(h) + lyr.v_proj(h) + lyr.down_proj(torch.relu(lyr.up(h)))
        logits = self.lm_head(h)
        loss = None
        if labels is not None:
            loss = torch.nn.functional.cross_entropy(
                logits[:, :-1, :].reshape(-1, logits.size(-1)),
                labels[:, 1:].reshape(-1),
                ignore_index=-100,
            )
        return types.SimpleNamespace(
            loss=loss,
            logits=logits,
            hidden_states=(h, h) if output_hidden_states else None,
        )


class _MiniTokenizer:
    pad_token_id = 0
    eos_token_id = 1

    def apply_chat_template(
        self, messages, add_generation_prompt=False, return_tensors="pt"
    ):
        text = "|".join(m["content"] for m in messages)
        ids = [2 + (ord(c) % 28) for c in text[:18]] + (
            [1] if add_generation_prompt else []
        )
        return torch.tensor([ids], dtype=torch.long)


def _mini_peft_store():
    from peft import LoraConfig, get_peft_model

    base = _MiniLM()
    peft_model = get_peft_model(
        base,
        LoraConfig(
            r=4,
            lora_alpha=8,
            lora_dropout=0.0,
            target_modules=["q_proj", "v_proj"],
            task_type="CAUSAL_LM",
        ),
    )
    store = DeltaStore.__new__(DeltaStore)
    store.model_name = "tiny/lm"
    store.tok = _MiniTokenizer()
    store.model = peft_model
    store.lr = 1e-3
    store.steps = 2
    store.kl_lambda = 1.0
    store.kl_prompts = ["What is 2+2?", "Capital of France?"]
    store._base_logits = None
    store.capacity = 1
    store.deltas, store.keys, store.notes = {}, {}, {}
    store.router_config = ""
    store.revision = "tinyrev"
    store._zero()
    return store


def test_batched_logits_matches_serial_and_caches_base_canaries():
    store = _mini_peft_store()
    prompts = ["Short?", "A slightly longer prompt?", "Another one!"]
    serial = [store._logits(store.model, q) for q in prompts]
    batched = store._logits_batch(store.model, prompts, batch_size=2)
    assert len(batched) == len(serial)
    for s, b in zip(serial, batched):
        assert torch.allclose(s, b, atol=1e-5)

    # Cache hit on repeated _cached_base_logits calls
    calls = []
    orig_batch = store._logits_batch

    def counting_batch(m, ps, batch_size=16):
        calls.append(len(ps))
        return orig_batch(m, ps, batch_size=batch_size)

    store._logits_batch = counting_batch
    first = store._cached_base_logits(prompts)
    second = store._cached_base_logits(prompts)
    assert len(calls) == 1 and len(first) == len(second) == 3
    # Changing anchor_system invalidates cache cleanly
    store.anchor_system = "Be concise."
    store._cached_base_logits(prompts)
    assert len(calls) == 2


def test_inplace_peft_train_skips_model_reload_and_normalizes_keys(monkeypatch):
    store = _mini_peft_store()

    def forbidden_load(_name):
        raise AssertionError("load_model must not be called during in-place PEFT train")

    monkeypatch.setattr(adapters, "load_model", forbidden_load)
    pairs = [("Ann was born in", "Oslo"), ("The birthplace of Ann is", "Oslo")]

    for batched in (False, True):
        packed = adapters.train_adapter_packed(store, pairs, seed=7, batched=batched)
        assert packed["format"] == "int8-rows"
        unpacked = unpack_delta(packed)
        assert unpacked and all(".default." in k for k in unpacked)
        assert "__train__" not in store.model.peft_config
        assert store.model.active_adapter == "default"


# ---------------------------------------------------------------------------
# 5. Adapter vNext primitives: KLOD, Fisher, ActivationGate, ConformalKappa
# ---------------------------------------------------------------------------
def test_estimate_int8_bytes_matches_qwen15b_shapes():
    # Current 28-layer q_proj + v_proj rank-2 exact size
    assert (
        estimate_int8_bytes(
            1536, 8960, 28, r=2, targets=("q_proj", "v_proj"), kv_hidden_size=256
        )
        == 372960
    )
    # 6-layer down_proj rank-2 is 2.58x smaller; rank-1 is 4.58x smaller (B scales fixed)
    b_r2 = estimate_int8_bytes(1536, 8960, 6, r=2, targets=("down_proj",))
    b_r1 = estimate_int8_bytes(1536, 8960, 6, r=1, targets=("down_proj",))
    assert b_r2 == 144408 and b_r1 == 81420


def test_klod_loss_hinge_and_distribution_preservation():
    torch.manual_seed(0)
    base_logits = torch.randn(2, 6, 12)
    labels = torch.tensor(
        [[-100, -100, -100, 3, 4, -100], [-100, -100, 5, 6, -100, -100]]
    )
    mask = torch.tensor([[1, 1, 1, 1, 1, 0], [1, 1, 1, 1, 0, 0]])

    # Identical logits -> zero non-target and prefix KL, positive hinge loss
    cur = base_logits.clone().requires_grad_(True)
    loss, parts = klod_loss(cur, base_logits, labels, attention_mask=mask, alpha=0.85)
    assert parts["non_target_kl"] == pytest.approx(0.0, abs=1e-6)
    assert parts["prefix_kl"] == pytest.approx(0.0, abs=1e-6)
    assert parts["target"] > 0.0
    loss.backward()
    assert cur.grad is not None and bool(torch.isfinite(cur.grad).all())

    # High target logit (p >> 0.85) -> hinge stops at 0 while keeping non-target KL = 0
    saturated = base_logits.clone()
    saturated[0, 2, 3] = 20.0
    saturated[0, 3, 4] = 20.0
    saturated[1, 1, 5] = 20.0
    saturated[1, 2, 6] = 20.0
    _, parts_sat = klod_loss(
        saturated, base_logits, labels, attention_mask=mask, alpha=0.85
    )
    assert parts_sat["target"] == pytest.approx(0.0, abs=1e-6)
    assert parts_sat["non_target_kl"] == pytest.approx(0.0, abs=1e-5)


def test_subject_negatives_and_diverse_rewrite_parsing():
    f = fact(
        "f1",
        "Danielle Darrieux",
        "The mother tongue of Danielle Darrieux is",
        "English",
    )
    negs = select_subject_negatives(f, k=3)
    assert len(negs) == 3
    assert all("Danielle Darrieux" in n for n in negs)
    assert all("language" not in n.lower() for n in negs)

    raw = (
        "1. Danielle Darrieux natively speaks\n"
        "2. What is Danielle Darrieux's native language?\n"
        "3. Which language is the mother tongue of Danielle Darrieux?\n"
        "4. Danielle Darrieux'in ana dili nedir?\n"
        "5. Irrelevant line without the name\n"
    )
    parsed = parse_diverse_rewrites(raw, f["probe"], f["subject"])
    assert len(parsed) == 4 and "ana dili" in parsed[3]


def test_activation_gate_calibration_roundtrip_and_hooks():
    pos = [
        torch.tensor([1.0, 0.05, 0.0, 0.0]),
        torch.tensor([0.98, -0.04, 0.02, 0.0]),
        torch.tensor([0.99, 0.01, -0.02, 0.0]),
    ]
    neg = [
        torch.tensor([0.0, 1.0, 0.0, 0.0]),
        torch.tensor([0.0, 0.0, 1.0, 0.0]),
        torch.tensor([-0.5, 0.5, 0.5, 0.0]),
    ]
    gate = calibrate_gate(pos, neg, layer=0)
    assert gate.score(pos[0]) > 0.9
    assert gate.score(neg[0]) == 0.0
    restored = gate_from_dict(gate_to_dict(gate))
    assert restored.gamma == gate.gamma and restored.layer == 0
    assert ActivationGate(torch.zeros(1536, dtype=torch.float16), 0.5).nbytes() == 3084

    # Attach hook on a tiny layer + lora_B module and verify gating scales delta output
    class _HookedNet(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.layers = torch.nn.ModuleList([torch.nn.Identity()])
            self.lora_B = torch.nn.ModuleDict({"default": torch.nn.Identity()})

        def forward(self, x):
            h = self.layers[0](x)
            return self.lora_B["default"](torch.ones_like(h))

    net = _HookedNet()
    handles = attach_gate_hooks(net, gate, adapter_name="default")
    try:
        out_pos = net(pos[0].view(1, 1, 4).expand(1, 3, 4))
        out_neg = net(neg[0].view(1, 1, 4).expand(1, 3, 4))
        assert float(out_pos.mean()) > 0.9
        assert float(out_neg.abs().max()) == 0.0
    finally:
        for h in handles:
            h.remove()


def test_conformal_kappa_and_train_adapter_vnext_end_to_end():
    ck = ConformalKappa([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0], alpha=0.1)
    assert ck.accepts(0.2) is True
    assert ck.accepts(1.5) is False
    assert ck.accepts(float("nan")) is False
    assert ck.p_value(1.5) == pytest.approx(1.0 / 11.0)
    assert ck.threshold() == pytest.approx(1.0)

    store = _mini_peft_store()
    spec = down_proj_spec(layers=[0], r=2)
    f = fact("f1", "Ann", "Ann was born in", "Oslo")
    pairs = [
        ("Ann was born in Oslo", "Noted: Ann was born in Oslo"),
        ("Ann was born in", "Oslo"),
    ]
    fisher = {
        "base_model.model.model.layers.0.down_proj.lora_A.default.weight": torch.ones(
            16, 24
        )
    }
    packed = train_adapter_vnext(
        store,
        spec,
        pairs,
        loss_mode="klod",
        subject_neg_prompts=select_subject_negatives(f, k=2),
        fisher_diag=fisher,
        lambda_fisher=1e-3,
        pack=True,
    )
    assert packed["format"] == "int8-rows"
    unpacked = unpack_delta(packed)
    assert len(unpacked) == 1 and "down_proj" in next(iter(unpacked))
    assert "__train_vnext__" not in store.model.peft_config
    assert store.model.active_adapter == "default"

    # Also verify fisher_penalty directly
    store.model.set_adapter("default")
    pen = fisher_penalty(
        store.model,
        {
            "base_model.model.model.layers.0.q_proj.lora_A.default.weight": torch.ones(
                16, 16
            )
        },
        gamma=2.0,
        adapter_name="default",
    )
    assert pen.ndim == 0 and float(pen.detach()) >= 0.0
