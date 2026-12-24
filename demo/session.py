"""The demo's only contact with a Ledger; recording and live mode both go through it."""

from __future__ import annotations

import ctypes
import math
import os
import threading
from pathlib import Path

MAX_CHARS = 300
NIXOS_CUDA = Path("/run/opengl-driver/lib")
FACT_FIELDS = ("subject", "probe", "answer")


def _text(value, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} is empty")
    if len(value) > MAX_CHARS:
        raise ValueError(f"{name} is longer than {MAX_CHARS} characters")
    return value.strip()


class Session:
    """One visitor's fact on a ledger: ask, write one fact, remove it again."""

    def __init__(self, ledger, hybrid=None):
        self.ledger = ledger
        self.hybrid = hybrid  # the experimental router (demo.hybrid), if loaded
        self.written: str | None = None
        self.count = 0
        self.lock = threading.RLock()

    def _reply(self, **fields) -> dict:
        return {**fields, "state_hash": self.ledger.state_hash()}

    def ask(self, query, hybrid=False) -> dict:
        query = _text(query, "question")
        if hybrid and self.hybrid is None:
            raise ValueError("the experimental router is not loaded")
        with self.lock:
            out = self.hybrid.ask(query) if hybrid else self.ledger.ask(query)
            entry = self.ledger.entries.get(out["entry"])
            return self._reply(
                answer=out["answer"],
                score=round(float(out["score"]), 4),
                entry=entry and {k: entry[k] for k in FACT_FIELDS},
                **{k: out[k] for k in ("limit", "veto") if k in out},
            )

    def write(self, fact) -> dict:
        if not isinstance(fact, dict):
            raise ValueError("fact is not an object")
        clean = {k: _text(fact.get(k), k) for k in FACT_FIELDS}
        if clean["subject"].lower() not in clean["probe"].lower():
            raise ValueError("the question must contain the subject, word for word")
        with self.lock:
            self.remove()
            self.count += 1
            clean["id"] = f"demo-{self.count}"
            clean["teach"] = f"{clean['probe']} {clean['answer']}"
            event = self.ledger.write(clean)
            if event["action"] != "reject":
                self.written = clean["id"]
            tried = [d for d in event.get("tried", {}).values() if math.isfinite(d)]
            return self._reply(
                action=event["action"],
                seconds=event["seconds"],
                divergence=event.get("kld", min(tried, default=None)),
                limit=self.ledger.kappa,
            )

    def remove(self) -> dict:
        """Take the visitor's fact out; retract also covers a merge into a stored entry."""
        with self.lock:
            if self.written is not None:
                self.ledger.retract(self.written)
                self.written = None
            return self._reply()

    def handle(self, op: str, args: dict) -> dict:
        if op == "ask":
            return self.ask(args.get("query"), args.get("hybrid") is True)
        if op == "write":
            return self.write(args.get("fact"))
        if op == "remove":
            return self.remove()
        raise ValueError(f"unknown operation {op!r}")


def _with_turkish_wordings(ledger):
    """Train Turkish facts on fixed question forms.

    The model is asked for rewrites in English and answers in English, so a Turkish
    subject is usually lost ("Turkey") and the adapter learns one wording only.
    shortcut: every fact gets all three forms, also the ones that do not fit its answer.
    """
    from relic.verifier import is_turkish_query

    by_model = ledger._rewrites

    def rewrites(fact):
        probe = fact["probe"].rstrip(" ?.:")
        if not is_turkish_query(probe):
            return by_model(fact)
        return [f"{probe} {word}?" for word in ("nedir", "neresidir", "kimdir")]

    ledger._rewrites = rewrites
    return ledger


def _find_nixos_cuda() -> None:
    """NixOS keeps libcuda outside the loader's path and has no /sbin/ldconfig."""
    lib = NIXOS_CUDA / "libcuda.so.1"
    if lib.exists():
        os.environ.setdefault("TRITON_LIBCUDA_PATH", str(NIXOS_CUDA))
        ctypes.CDLL(str(lib), mode=ctypes.RTLD_GLOBAL)


def open_ledger(model: str, path: str | None = None, network: str | None = None):
    """The project's default ledger, or a saved one. The file is only read.

    `network`: a trained hypernetwork, which writes each fact in one pass.
    """
    _find_nixos_cuda()
    # a write peaks near 4.7 GB; without this, fragmentation adds enough to fail on 8 GB
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    from relic.ledger import DEFAULT_ADAPTER_MODE, DeltaStore, Ledger
    from relic.router import make_scorer

    if path is None:
        return _with_turkish_wordings(
            Ledger.default(
                model, scorer_name="lang_split", device="cpu", network=network
            )
        )
    store = DeltaStore(model, steps=16, capacity=1, adapter_mode=DEFAULT_ADAPTER_MODE)
    scorer = make_scorer("lang_split", device="cpu")
    parts = None
    if network is not None:
        from relic.hypernetwork import Parts

        parts = Parts(store.model, store.tok, network)
    return _with_turkish_wordings(Ledger.from_file(path, store, scorer, parts=parts))
