"""The experimental router of prereg entry 173 (draft): hybrid scores plus answer type.

It reads the same ledger as the default router and changes nothing in it.
"""

from __future__ import annotations

import sys
from pathlib import Path

CONFIRM = (
    Path(__file__).resolve().parents[1] / "archive/sandbox/live_learning/confirm"
)


class Hybrid:
    def __init__(self, ledger, relenc, verifier, typer):
        self.ledger, self.relenc = ledger, relenc
        self.verifier, self.typer = verifier, typer
        self.router, self.built_at = None, -1

    @classmethod
    def load(cls, ledger):
        """On the CPU: the GPU is full with the language model on 8 GB."""
        sys.path.insert(0, str(CONFIRM))
        from answer_type import AnswerTyper

        from relic.router import make_scorer
        from relic.verifier import make_verifier

        encoder = make_scorer("mpnet", device="cpu").model
        typer = AnswerTyper(
            lambda texts: encoder.encode(
                texts, normalize_embeddings=True, show_progress_bar=False
            )
        )
        relenc = make_scorer("relenc", device="cpu")
        return cls(ledger, relenc, make_verifier("bge_m3", device="cpu"), typer)

    def _current(self):
        """The router over the stored entries; every write and removal grows the log."""
        if self.built_at != len(self.ledger.log):
            from answer_type import hybrid_router

            from relic.router_index import SubjectIndex

            index = SubjectIndex(morphology=True)
            for fid, entry in self.ledger.entries.items():
                index.add(fid, entry, phrasings=self.ledger.phrasings[fid])
            self.router = hybrid_router(index, self.relenc, self.verifier)
            self.built_at = len(self.ledger.log)
        return self.router

    def route(self, query: str) -> dict:
        from answer_type import asked_type, compatible

        router = self._current()
        fid, score = router.route(query)
        mode = router._query_mode(query)
        limit = {"tr": router.tau_tr, "en_q": router.tau_q}.get(mode, router.tau)
        out = {"entry": fid, "score": score, "limit": round(limit, 4)}
        asked = asked_type(query)
        if fid is not None and asked is not None:
            answer = self.ledger.entries[fid]["answer"]
            stored = self.typer.types([answer])[answer]
            if not compatible(asked, stored):
                out |= {"entry": None, "veto": {"asked": asked, "stored": stored}}
        return out

    def ask(self, query: str) -> dict:
        from relic.serving import base_answer, serve_expert

        with self.ledger.lock:
            out = self.route(query)
            store = self.ledger.store
            if out["entry"] in store.deltas:
                return {**out, "answer": serve_expert(store, out["entry"], query)}
            return {**out, "entry": None, "answer": base_answer(store, query)}
