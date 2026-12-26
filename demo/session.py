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

    def __init__(self, ledger):
        self.ledger = ledger
        self.written: str | None = None
        self.count = 0
        self.lock = threading.RLock()

    def _reply(self, **fields) -> dict:
        return {**fields, "state_hash": self.ledger.state_hash()}

    def ask(self, query) -> dict:
        query = _text(query, "question")
        with self.lock:
            out = self.ledger.ask(query)
            entry = self.ledger.entries.get(out["entry"])
            return self._reply(
                answer=out["answer"],
                score=round(float(out["score"]), 4),
                entry=entry and {k: entry[k] for k in FACT_FIELDS},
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
            rung = event.get("rung")  # none: rejected, or the fact was stored already
            made_by = rung and ("network" if rung == "H" else "training")
            why = {}
            if event["action"] == "reject":
                why["rejected_rungs"] = event["rejected_rungs"]
            return self._reply(
                action=event["action"],
                made_by=made_by,
                **why,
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
            return self.ask(args.get("query"))
        if op == "write":
            return self.write(args.get("fact"))
        if op == "remove":
            return self.remove()
        raise ValueError(f"unknown operation {op!r}")


def _with_turkish_wordings(ledger):
    """Train Turkish facts on fixed question forms, when the network cannot write them.

    The model is asked for rewrites in English and answers in English, so a Turkish
    subject is usually lost ("Turkey") and the adapter learns one wording only.
    shortcut: every fact gets all three forms, also the ones that do not fit its answer.
    """
    from relic.relations import is_turkish_query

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


def open_ledger(network, path: str | None = None):
    """An empty ledger on this network, or a saved one. The file is only read."""
    _find_nixos_cuda()
    # training a part peaks near 7.1 GB; without this, fragmentation adds enough to fail on 8 GB
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    from relic.ledger import Ledger

    # the sentence encoders run on the CPU: the model fills an 8 GB GPU
    ledger = Ledger.default(network, device="cpu")
    if path is not None:
        ledger = Ledger.from_file(path, ledger.store, ledger.scorer, ledger.parts)
    return _with_turkish_wordings(ledger)
