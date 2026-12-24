"""Regression tests covering the 18 reliability, security, and speed audit fixes."""

from __future__ import annotations

import contextlib
import pickle
import sys
import types
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")

CONFIRM = Path(__file__).parents[1] / "archive/sandbox/live_learning/confirm"
sys.path.insert(0, str(CONFIRM))
sys.path.insert(0, str(CONFIRM.parent / "text"))

import relic.adapter_vnext as adapter_vnext  # noqa: E402
import relic.adapters as adapters  # noqa: E402
import relic.ledger as ledger_mod  # noqa: E402
import relic.serving as serving  # noqa: E402
from relic.adapter_vnext import (  # noqa: E402
    attach_gate_hooks,
    calibrate_gate,
    down_proj_spec,
    train_adapter_vnext,
)
from relic.adapters import exact_rows, int8_delta, pack_int8, unpack_delta  # noqa: E402
from relic.ledger import DeltaStore, Ledger, _PackedDeltaMap  # noqa: E402
from relic.router import BiScorer, CrossScorer, SubjectIndex  # noqa: E402
from relic.verifier import QwenRerankerVerifier, RerankerVerifier  # noqa: E402
from test_ledger import TableScorer, fact, make_ledger  # noqa: E402
from test_vnext_upgrades import (  # noqa: E402
    _mini_peft_store,
    _StubQwenModel,
    _StubQwenTokenizer,
)


# ---------------------------------------------------------------------------
# #1: NaN-safe forward KL under extreme base logits
# ---------------------------------------------------------------------------
def test_forward_kl_is_nan_safe_under_extreme_base_logits():
    base = torch.tensor([-1000.0, 0.0, -500.0, 1.0])
    cur = torch.tensor([0.5, 0.2, -0.3, 0.8], requires_grad=True)
    # Verify old formula would actually underflow softmax to 0.0
    assert float(torch.softmax(base, -1)[0]) == 0.0

    kl = DeltaStore._forward_kl(cur, base)
    assert bool(torch.isfinite(kl))
    kl.backward()
    assert cur.grad is not None and bool(torch.isfinite(cur.grad).all())


# ---------------------------------------------------------------------------
# #2: try...finally state protection & disable_adapter fast path
# ---------------------------------------------------------------------------
def test_serving_and_store_restore_deltas_on_exception():
    class _BoomStore:
        def __init__(self, with_disable: bool = False):
            self.deltas = {"a": {"x": 1}, "b": {"x": 2}}
            self.materialize_calls = 0
            self.model = types.SimpleNamespace(device="cpu")
            if with_disable:
                self.disable_used = 0

                @contextlib.contextmanager
                def _disable():
                    self.disable_used += 1
                    yield

                self.model.disable_adapter = _disable

        def materialize(self):
            self.materialize_calls += 1

        def answer(self, q, system=None, max_new_tokens=64):
            raise RuntimeError("boom")

    s = _BoomStore(with_disable=False)
    with pytest.raises(RuntimeError, match="boom"):
        serving.serve_expert(s, "a", "q?")
    assert set(s.deltas) == {"a", "b"}

    with pytest.raises(RuntimeError, match="boom"):
        serving.base_answer(s, "q?")
    assert set(s.deltas) == {"a", "b"}

    srv = serving.Server(s)
    with pytest.raises(RuntimeError, match="boom"):
        srv.adapter("a", "q?")
    assert set(s.deltas) == {"a", "b"}

    # When disable_adapter is available, base_answer skips materialize entirely
    s_fast = _BoomStore(with_disable=True)
    with pytest.raises(RuntimeError, match="boom"):
        serving.base_answer(s_fast, "q?")
    assert s_fast.disable_used == 1
    assert s_fast.materialize_calls == 0


# ---------------------------------------------------------------------------
# #3: weights_only=True safe loading on v1, v2, v3 & malicious pickle rejection
# ---------------------------------------------------------------------------
def test_ledger_loads_safely_with_weights_only_and_rejects_malicious_pickle(tmp_path):
    # v1 fixture (format 1 uses Ledger.load, still with default weights_only=True)
    v1_path = Path(__file__).parent / "data/ledger_v1.ledger"
    loaded_v1 = make_ledger()
    loaded_v1.load(v1_path)
    assert len(loaded_v1.entries) > 0

    # v2 roundtrip
    led = make_ledger()
    d1 = int8_delta({"m.lora_A": {"A": torch.ones(2, 3), "B": torch.ones(3, 2)}})
    led.commit(fact("a", "Ann", "Ann was born in", "Oslo"), d1)
    p2 = tmp_path / "v2.ledger"
    led.save(p2)
    loaded_v2 = Ledger.from_file(p2, make_ledger().store, TableScorer())
    assert loaded_v2.state_hash() == led.state_hash()

    # Malicious pickle payload must be rejected by default
    class _Exploit:
        def __reduce__(self):
            return (eval, ("1 + 1",))

    bad = tmp_path / "evil.ledger"
    bad.write_bytes(pickle.dumps(_Exploit(), protocol=2))
    with pytest.raises((pickle.UnpicklingError, RuntimeError)):
        Ledger.from_file(bad, make_ledger().store, TableScorer())


# ---------------------------------------------------------------------------
# #4: ActivationGate batch & attention_mask padding safety
# ---------------------------------------------------------------------------
def test_activation_gate_handles_batches_padding_and_cached_decode():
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

    class _BatchedNet(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.layers = torch.nn.ModuleList([torch.nn.Identity()])
            self.lora_B = torch.nn.ModuleDict({"default": torch.nn.Identity()})

        def forward(self, x, attention_mask=None):
            h = self.layers[0](x)
            return self.lora_B["default"](torch.ones_like(h))

    net = _BatchedNet()
    handles = attach_gate_hooks(net, gate, adapter_name="default")
    try:
        # Row 0: positive at pos 1, padded negative at pos 2 (mask=[1,1,0])
        # Row 1: negative at pos 2 (mask=[1,1,1])
        x = torch.stack(
            [
                torch.stack([neg[0], pos[0], neg[0]]),
                torch.stack([pos[0], pos[0], neg[0]]),
            ]
        )
        mask = torch.tensor([[1, 1, 0], [1, 1, 1]])
        out = net(x, attention_mask=mask)
        assert float(out[0].mean()) > 0.9
        assert float(out[1].abs().max()) == 0.0

        # Subsequent cached decode step (seqlen=1) reuses per-item (2, 1, 1) gate
        decode_x = torch.zeros(2, 1, 4)
        decode_out = net(decode_x)
        assert float(decode_out[0].mean()) > 0.9
        assert float(decode_out[1].abs().max()) == 0.0
    finally:
        for h in handles:
            h.remove()


# ---------------------------------------------------------------------------
# #5: notless_eval removal KeyError safety + word_hit summarize fields
# ---------------------------------------------------------------------------
def test_notless_eval_summarize_word_hit_and_batch_revoke_restored_safety():
    import notless_eval

    # Batch-revoking both superseded and superseding entries leaves restored id absent
    led = make_ledger()
    led.keep_history = True
    d1 = int8_delta({"m.lora_A": {"A": torch.ones(2, 3), "B": torch.ones(3, 2)}})
    d2 = int8_delta({"m.lora_A": {"A": torch.ones(2, 3) * 2, "B": torch.ones(3, 2)}})
    f1 = fact("a", "Ann", "Ann was born in", "Oslo")
    f2 = fact("b", "Ann", "Ann was born in", "Bergen")
    led.commit(f1, d1)
    led.commit(f2, d2)
    # Revoke superseding "b" first (restores "a"), then revoke "a"
    revokes = [led.revoke("b"), led.revoke("a")]
    assert revokes[0].get("restored") == "a"
    assert "a" not in led.entries
    # Guarded loop skips "a" cleanly instead of raising KeyError
    restored_seen = [
        ev["restored"]
        for ev in revokes
        if ev.get("restored") and ev["restored"] in led.entries
    ]
    assert restored_seen == []

    report = {
        "entries": 1,
        "events": [{"action": "insert", "rung": "A1", "seconds": 1.0}],
        "rows": [
            {
                "reading": "edit",
                "id": "a",
                "q": "Ann was born in",
                "answer": "Oslo",
                "route": "a",
                "route_tau": "a",
                "base": "Paris",
                "response": "Oslo",
            }
        ],
        "removal": {
            "rows": [
                {
                    "fact_id": "a",
                    "gone": True,
                    "gone_word": True,
                    "return": True,
                    "return_word": True,
                    "same_text": True,
                    "base_hit": False,
                }
            ],
            "retention": 1.0,
            "retention_word": 1.0,
            "retention_n": 1,
            "seconds_per_removal": 0.01,
            "seconds_from_log": [0.01],
            "restored_reads": [],
        },
        "wrong_route": [
            {
                "question": "q",
                "answer": "cat",
                "adapter": "a",
                "response": "caterpillar",  # substring hit=True, word_hit=False
                "word_base": True,
                "saved": {"both_r2": True, "adapter_r2": True},
                "saved_word": {"both_r2": True, "adapter_r2": True},
            }
        ],
        "wrong_route_skipped": 0,
        "general": [
            {
                "id": "g1",
                "routed": False,
                "forced_correct": True,
                "base_correct": True,
                "forced_both_r2": True,
                "response": "A",
            }
        ],
    }
    s = notless_eval.summarize(report)
    assert s["removal"]["gone_word"] == 1.0
    assert s["removal"]["return_word"] == 1.0
    assert s["removal"]["retention_word"] == 1.0
    assert s["wrong_route"]["retained_64_tokens"] == 1.0
    assert s["wrong_route"]["retained_word_64_tokens"] == 0.0


# ---------------------------------------------------------------------------
# #6: Bounded LRU caches + invalidation on revoke/retract
# ---------------------------------------------------------------------------
def test_lru_caches_evict_and_revoke_purges_verifier_cache():
    tok = _StubQwenTokenizer()
    mod = _StubQwenModel()
    v = QwenRerankerVerifier(
        device="cpu", fp16=False, cache_maxsize=2, _model=mod, _tokenizer=tok
    )
    entries = [
        fact(f"f{i}", "France", f"Fact {i} about France is", "Paris") for i in range(3)
    ]
    for e in entries:
        v.score_batch([{"clause": "What about France?", "entry": e}])
    assert len(v._cache) == 2

    # BiScorer & CrossScorer LRU bounds (even when a single call exceeds maxsize)
    bi = BiScorer.__new__(BiScorer)
    bi.prefix = ""
    bi._cache = ledger_mod.OrderedDict()
    bi._cache_maxsize = 2
    bi.model = types.SimpleNamespace(
        encode=lambda xs, batch_size=128, normalize_embeddings=True: torch.ones(
            len(xs), 4
        ).numpy()
    )
    assert len(bi.sims("q", ["a", "b", "c"])) == 3
    assert len(bi._cache) == 2
    bi.clear_cache()
    assert len(bi._cache) == 0

    cr = CrossScorer.__new__(CrossScorer)
    cr._cache = ledger_mod.OrderedDict()
    cr._cache_maxsize = 2
    cr.model = types.SimpleNamespace(
        predict=lambda pairs, batch_size=128, show_progress_bar=False: (
            [0.5] * len(pairs)
        )
    )
    assert len(cr.sims("q", ["k1", "k2", "k3"])) == 3
    assert len(cr._cache) == 2

    # Ledger.revoke clears verifier cache so revoked fact text is purged
    led = Ledger(
        make_ledger().store,
        scorer=None,
        tau=0.5,
        slot_theta=0.85,
        router_mode="vnext",
        verifier=v,
    )
    d1 = int8_delta({"m.lora_A": {"A": torch.ones(2, 3), "B": torch.ones(3, 2)}})
    led.commit(entries[0], d1)
    v.score_batch([{"clause": "What about France?", "entry": entries[0]}])
    assert len(v._cache) > 0
    led.revoke("f0")
    assert len(v._cache) == 0


# ---------------------------------------------------------------------------
# #7: Ledger.load materializes store when model is present
# ---------------------------------------------------------------------------
def test_ledger_load_calls_store_materialize(tmp_path):
    led = make_ledger()
    d1 = int8_delta({"m.lora_A": {"A": torch.ones(2, 3), "B": torch.ones(3, 2)}})
    led.commit(fact("a", "Ann", "Ann was born in", "Oslo"), d1)
    p = tmp_path / "mat.ledger"
    led.save(p)

    target = make_ledger()
    target.store.model = object()  # enables _can_train()
    called = []
    target.store.materialize = lambda: called.append(True)
    target.load(p)
    assert called == [True]


# ---------------------------------------------------------------------------
# #8 & #18: Pre-tokenization, cached base logits, batched_train persistence, no duplicate helper
# ---------------------------------------------------------------------------
def test_pretokenization_batched_train_and_deduplication(tmp_path, monkeypatch):
    assert not hasattr(adapter_vnext, "_prepare_pair_batch")

    store = _mini_peft_store()
    store.steps = 4
    tok_calls = []
    orig_tpl = store.tok.apply_chat_template

    def counting_tpl(*a, **k):
        tok_calls.append(1)
        return orig_tpl(*a, **k)

    store.tok.apply_chat_template = counting_tpl
    pairs = [("Ann was born in", "Oslo"), ("The birthplace of Ann is", "Oslo")]

    # Warm base cache, then train 4 steps: tokenizer should run ONLY once per pair + once per kl_prompt
    store._cached_base_logits(store.kl_prompts)
    tok_calls.clear()
    adapters.train_adapter_packed(store, pairs, seed=5, batched=True)
    # 2 pairs * 2 (prompt + full) + 2 kl_prompts = 6 calls total (NOT 6 * 4 steps = 24!)
    assert len(tok_calls) == 6

    # train_adapter_vnext also pre-tokenizes once across steps
    tok_calls.clear()
    train_adapter_vnext(
        store,
        down_proj_spec(layers=[0], r=2),
        pairs,
        subject_neg_prompts=["Where is Ann located?"],
        pack=True,
    )
    # 2 pairs*2 + 2 kl + 1 neg = 7 calls (NOT scaling with store.steps=4)
    assert len(tok_calls) == 7

    # Ledger(batched_train=True) persists & passes batched=True in _ladder
    led_store = make_ledger().store
    led_store.kl_lambda = 1.0
    led = Ledger(
        led_store,
        TableScorer(),
        0.75,
        0.9,
        batched_train=True,
        adapter_mode="legacy",
    )
    seen_kw = []
    monkeypatch.setattr(
        ledger_mod,
        "train_adapter_packed",
        lambda st, ps, sd, **kw: (
            seen_kw.append(kw)
            or pack_int8({"m.lora_A": {"A": torch.ones(2, 3), "B": torch.ones(3, 2)}})
        ),
    )
    monkeypatch.setattr(led, "_rewrites", lambda f: [])
    monkeypatch.setattr(led.store, "_expert_kld", lambda d, p: 0.1)
    led.write(fact("a", "Ann", "Ann was born in", "Oslo"))
    assert seen_kw and seen_kw[0].get("batched") is True

    p = tmp_path / "batched.ledger"
    led.save(p)
    reloaded = Ledger.from_file(p, make_ledger().store, TableScorer())
    assert reloaded.batched_train is True
    assert reloaded.state_hash() == led.state_hash()


# ---------------------------------------------------------------------------
# #9 & #10: _PackedDeltaMap bounded LRU + materialize narrow slice & skip
# ---------------------------------------------------------------------------
def test_packed_delta_map_lru_and_materialize_skip():
    packed = {
        f"f{i}": pack_int8(
            {"m.lora_A": {"A": torch.full((2, 4), float(i + 1)), "B": torch.ones(4, 2)}}
        )
        for i in range(4)
    }
    dm = _PackedDeltaMap(packed, maxsize=2)
    assert len(dm) == 4 and "f0" in dm
    # Narrow access returns rank 2, __getitem__ returns padded rank 16
    assert dm.get_narrow("f0")["m.lora_A"]["A"].shape == (2, 4)
    assert dm["f0"]["m.lora_A"]["A"].shape == (16, 4)
    for k in ("f0", "f1", "f2", "f3"):
        dm.get_narrow(k)
    assert len(dm._narrow_cache) == 2
    assert list(dm._narrow_cache.keys()) == ["f2", "f3"]

    # DeltaStore.materialize skips redundant _zero() on repeated identical single delta
    store = _mini_peft_store()
    # Match mini_peft_store's q_proj lora_A key
    q_key = next(
        n for n, _ in store.model.named_parameters() if "q_proj.lora_A.default" in n
    )
    narrow_delta = {
        q_key: {"A": torch.ones(2, 16) * 0.5, "B": torch.ones(16, 2) * 0.25}
    }
    store.deltas = {"f1": narrow_delta}
    zero_calls = []
    orig_zero = store._zero
    store._zero = lambda: (zero_calls.append(1), orig_zero())[1]

    store.materialize()
    assert len(zero_calls) == 1
    # Calling materialize again with the exact same single delta object is a no-op
    store.materialize()
    assert len(zero_calls) == 1
    # Verify only rows [:2] were written and rows [2:] remain 0
    pa = dict(store.model.named_parameters())[q_key]
    assert torch.allclose(pa[:2], torch.full((2, 16), 0.5))
    assert torch.allclose(pa[2:], torch.zeros(2, 16))


# ---------------------------------------------------------------------------
# #11: exact_rows row-0 fast pre-check
# ---------------------------------------------------------------------------
def test_exact_rows_rejects_non_int8_fp32_and_accepts_quantized():
    torch.manual_seed(0)
    fp32 = torch.randn(64, 32)
    assert exact_rows(fp32) is None

    # A tensor that is quantized int8 rows (via pack_int8 -> unpack) is accepted
    rec = pack_int8({"k": {"A": fp32[:2], "B": fp32[:16, :2]}})
    a_deq = unpack_delta(rec)["k"]["A"]
    assert exact_rows(a_deq) is not None


# ---------------------------------------------------------------------------
# #12: Contradictory vnext + use_rewrites_in_verifier=True fails fast
# ---------------------------------------------------------------------------
def test_ledger_rejects_contradictory_vnext_rewrite_config():
    class _NoRewriteVerifier:
        use_rewrites = False

        def config_id(self):
            return "no_rw"

        def score_batch(self, items):
            return [0.0] * len(items)

    with pytest.raises(ValueError, match="use_rewrites_in_verifier"):
        Ledger(
            make_ledger().store,
            scorer=None,
            tau=0.5,
            slot_theta=0.85,
            router_mode="vnext",
            verifier=_NoRewriteVerifier(),
            use_rewrites_in_verifier=True,
        )


# ---------------------------------------------------------------------------
# #13: DeltaStore.answer forwards max_new_tokens & forced uses it
# ---------------------------------------------------------------------------
def test_answer_and_forced_forward_max_new_tokens():
    import notless_eval

    seen = {}

    class _FakeGenModel:
        device = "cpu"

        def generate(self, ids, **kw):
            seen.update(kw)
            return torch.tensor([[1, 2, 3]])

    class _FakeTok:
        eos_token_id = 1

        def apply_chat_template(self, *a, **k):
            return torch.tensor([[1, 2]])

        def decode(self, ids, skip_special_tokens=True):
            return "A"

    store = DeltaStore.__new__(DeltaStore)
    store.model = _FakeGenModel()
    store.tok = _FakeTok()
    store.deltas = {}
    store.materialize = lambda: None

    assert store.answer("Q?", max_new_tokens=8) == "A"
    assert seen["max_new_tokens"] == 8

    # notless_eval.forced passes max_new_tokens and uses get_narrow when available
    dm = _PackedDeltaMap(
        {"f1": pack_int8({"m": {"A": torch.ones(2, 3), "B": torch.ones(3, 2)}})}
    )
    out = notless_eval.forced(store, dm, "f1", "Q?", max_new_tokens=5)
    assert out == "A"
    assert seen["max_new_tokens"] == 5
    assert store.deltas["f1"]["m"]["A"].shape == (2, 3)


# ---------------------------------------------------------------------------
# #14 & #17: SubjectIndex span preference, short uppercase subject, precomputed keys
# ---------------------------------------------------------------------------
def test_subject_index_span_preference_short_subject_and_cached_keys():
    idx = SubjectIndex(morphology=True)
    # 2-char uppercase main subject (not just alias) must be case-sensitive
    idx.add("us", fact("us", "US", "The capital of the US is", "Washington"))
    assert idx.candidates("What is the capital of the US?")[0] == ["us"]
    assert idx.candidates("Tell us about the weather.")[0] == []

    # Longer token span beats shorter span at equal tier
    idx.add("ny", fact("ny", "New York City", "New York City is in", "USA"))
    q_ny = "Where is New York City located?"
    fids, spans = idx.candidates(q_ny)
    assert fids == ["ny"]
    s0, s1 = spans[0]
    assert q_ny[s0:s1] == "New York City"

    # Precomputed relation keys update on update_phrasings and clear on remove
    keys_before = idx.get_relation_keys("ny")
    assert len(keys_before) == 1
    idx.update_phrasings("ny", ["Which country holds New York City?"])
    keys_after = idx.get_relation_keys("ny")
    assert len(keys_after) == 2
    idx.remove("ny")
    assert idx.get_relation_keys("ny") == []


# ---------------------------------------------------------------------------
# #15: trim() is safe when _LIBC is None (non-glibc platform)
# ---------------------------------------------------------------------------
def test_serving_trim_safe_without_libc(monkeypatch):
    monkeypatch.setattr(serving, "_LIBC", None)
    serving.trim()


# ---------------------------------------------------------------------------
# #16: Device preservation in fallback train_adapter_packed
# ---------------------------------------------------------------------------
def test_train_adapter_packed_preserves_cpu_device(monkeypatch):
    moved_to = []

    class _CpuModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.w = torch.nn.Parameter(torch.zeros(2, 2))

        def to(self, dev):
            moved_to.append(str(dev))
            return super().to(dev)

    store = types.SimpleNamespace(model=_CpuModel())
    raw = {"m.lora_A": {"A": torch.ones(2, 3), "B": torch.ones(3, 2)}}
    monkeypatch.setattr(adapters, "train_one", lambda *a, **k: raw)
    adapters.train_adapter_packed(store, [("q", "a")], seed=1)
    assert moved_to == ["cpu", "cpu"]


def test_reranker_verifier_cache_bounds_and_clear():
    v = RerankerVerifier.__new__(RerankerVerifier)
    v._cache = ledger_mod.OrderedDict()
    v._cache_maxsize = 2
    v.use_rewrites = False
    v.max_chars = 512
    v.model = types.SimpleNamespace(
        predict=lambda pairs, batch_size=128, show_progress_bar=False: (
            [0.0] * len(pairs)
        )
    )
    e1 = fact("f1", "Ann", "Ann was born in", "Oslo")
    e2 = fact("f2", "Ann", "Ann works as", "Doctor")
    e3 = fact("f3", "Ann", "Ann speaks", "Norwegian")
    scores = v.score_batch(
        [
            {"clause": "q", "entry": e1},
            {"clause": "q", "entry": e2},
            {"clause": "q", "entry": e3},
        ]
    )
    assert len(scores) == 3
    assert len(v._cache) == 2
    v.clear_cache()
    assert len(v._cache) == 0


# ---------------------------------------------------------------------------
# Pillar C: depth_down_proj_spec, ask_multihop, clean_hop_entity, flock save/load
# ---------------------------------------------------------------------------
def test_depth_down_proj_spec_maps_layer_counts_proportionally():
    from relic.adapter_vnext import depth_down_proj_spec

    assert depth_down_proj_spec(24)["layers"] == [17, 18, 19, 20, 21]
    assert depth_down_proj_spec(28)["layers"] == [20, 21, 22, 23, 24, 25]
    assert depth_down_proj_spec(36)["layers"] == [25, 26, 27, 28, 29, 30, 31, 32]
    assert depth_down_proj_spec(32)["targets"] == ["down_proj"]


def test_staged_multihop_routing_and_exact_hop_provenance(tmp_path):
    from relic.ledger import clean_hop_entity

    assert clean_hop_entity("The capital of Kaeloria is Velmont.") == "Velmont"
    assert clean_hop_entity("It is Solarian.") == "Solarian"

    led = make_ledger()
    d1 = pack_int8({"m.lora_A": {"A": torch.ones(2, 3), "B": torch.ones(3, 2)}})
    d2 = pack_int8({"m.lora_A": {"A": torch.ones(2, 3) * 2, "B": torch.ones(3, 2)}})
    led.commit(fact("h1", "Kaeloria", "The capital of Kaeloria is", "Velmont"), d1)
    led.commit(
        fact("h2", "Velmont", "The official language of Velmont is", "Solarian"), d2
    )

    # Stub serve_expert / base_answer via store.answer
    answers = {
        "h1": "The capital of Kaeloria is Velmont.",
        "h2": "Solarian.",
    }
    led.store.materialize = lambda: None
    led.store.answer = lambda q, system=None, max_new_tokens=64: (
        answers[next(iter(led.store.deltas))] if led.store.deltas else "Unknown"
    )

    out = led.ask_multihop(
        [
            "The capital of Kaeloria is",
            "The official language of {prev} is",
        ]
    )
    assert out["entries"] == ["h1", "h2"]
    assert out["hops"][0]["entity"] == "Velmont"
    assert out["answer"] == "Solarian."

    # Multi-process flock save/load roundtrip works cleanly
    p = tmp_path / "locked.ledger"
    led.save(p)
    assert p.with_name(f"{p.name}.lock").exists()
    reloaded = Ledger.from_file(p, make_ledger().store, TableScorer())
    assert reloaded.state_hash() == led.state_hash()


def test_legacy_adapter_with_unified_prompts_emits_warning_and_ntkl_loss_variants():
    import warnings

    from relic.adapter_vnext import klod_loss
    from relic.ledger import LEGACY_PROMPTS, use_prompts

    unified_store = make_ledger().store
    unified_store.model = torch.nn.Linear(2, 2)
    unified_store.train_system = "Answer briefly."
    unified_store.anchor_system = "Answer briefly."
    unified_store.system = "Answer briefly."

    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        Ledger(unified_store, TableScorer(), adapter_mode="legacy")
    assert any("uncalibrated" in str(x.message) for x in w)

    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        Ledger(unified_store, TableScorer(), adapter_mode="vnext_klod")
        Ledger(unified_store, TableScorer(), adapter_mode="vnext_ntkl")
    assert not any("uncalibrated" in str(x.message) for x in w)

    use_prompts(unified_store, LEGACY_PROMPTS)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        Ledger(unified_store, TableScorer(), adapter_mode="legacy")
    assert not any("uncalibrated" in str(x.message) for x in w)

    # Verify klod_loss target_loss variants ("hinge", "ce", "hinge_first_ce_tail")
    logits = torch.randn(2, 6, 11, requires_grad=True)
    base = logits.detach().clone()
    labels = torch.tensor([[-100, -100, 3, 5, 7, -100], [-100, -100, -100, 2, 4, 6]])
    mask = torch.ones(2, 6, dtype=torch.long)
    for mode in ("hinge", "ce", "hinge_first_ce_tail"):
        logits.grad = None
        loss, parts = klod_loss(
            logits, base, labels, mask, alpha=0.99, target_loss=mode
        )
        assert torch.isfinite(loss)
        assert parts["target"] > 0.0
        loss.backward()
        assert logits.grad is not None and torch.isfinite(logits.grad).all()


def test_write_self_check_retries_at_28_steps_when_probe_misses(monkeypatch):
    import relic.adapter_vnext as av

    led = make_ledger()
    led.adapter_mode = "vnext_klod"
    led.klod_alpha = 0.99
    led.klod_target_loss = "hinge_first_ce_tail"
    led.write_self_check = True
    led.store.kl_lambda = 1.0
    led.store.steps = 16
    led.store.model = object()
    led.store.materialize = lambda: None
    seen_steps = []

    def fake_train(store, spec, pairs, **kw):
        seen_steps.append(store.steps)
        return pack_int8({"m.lora_A": {"A": torch.ones(2, 3), "B": torch.ones(3, 2)}})

    monkeypatch.setattr(
        av,
        "depth_down_proj_spec",
        lambda m, r=2: {"r": r, "targets": ["down_proj"], "layers": [20], "fa": False},
    )
    monkeypatch.setattr(av, "train_adapter_vnext", fake_train)
    monkeypatch.setattr(led, "_rewrites", lambda f: [])
    monkeypatch.setattr(led.store, "_expert_kld", lambda d, p: 0.05)
    led.store.answer = lambda q, max_new_tokens=32: "1983"  # misses "1982"

    ev = led.write(fact("z1", "Bob", "When was Bob born?", "1982"))
    assert seen_steps == [16, 28]
    assert led.store.steps == 16
    assert ev["rung"] == "A1_S28"


def test_ledger_defaults_match_e172_promoted_config():
    from relic.ledger import DEFAULT_ADAPTER_MODE, KAPPA_VNEXT
    from relic.router import DEFAULT_SCORER

    store = make_ledger().store
    led = Ledger(store, TableScorer())
    assert DEFAULT_ADAPTER_MODE == "vnext_klod"
    assert DEFAULT_SCORER == "lang_split"
    assert led.adapter_mode == "vnext_klod"
    assert led.klod_alpha == 0.99
    assert led.klod_target_loss == "hinge_first_ce_tail"
    assert led.write_self_check is True
    assert led.kappa == KAPPA_VNEXT == 1.0293
