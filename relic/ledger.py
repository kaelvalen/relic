"""The ledger: the facts written into one frozen model, each removable on its own.

A fact is an entry with a part, small int8 matrices for `down_proj` of a few layers, and the key
that opens it. The model itself never changes. The state hash is a function of the entries, their
writes and the settings, so removing the last fact gives back the hash from before it exactly.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
import re
import threading
import time
import warnings
from collections import ChainMap
from pathlib import Path

try:
    import fcntl as _FCNTL
except ImportError:  # pragma: no cover - Windows
    _FCNTL = None

import torch

from relic import training
from relic.adapters import (
    KEYED,
    NonFiniteAdapter,
    blob_to_record,
    framed,
    hash_text,
    packed_digest,
    record_to_blob,
    unpack_delta,
)
from relic.hypernetwork import Parts, key_of, shape_of, with_key
from relic.metrics import word_hit
from relic.names import (
    key_text,
    normalize,
    one_word_apart,
    resolve_reference,
    usable_aliases,
)
from relic.relations import default_scorer
from relic.store import HELDOUT_CANARIES, Store
from relic.training import B_MULT, LADDER

# p99 of held-out divergence over 300 benign trained parts of the model (entries 169, 172, 202)
KAPPA = {"Qwen/Qwen2.5-1.5B-Instruct": 1.0293, "google/gemma-2-2b-it": 1.5015}
LONGER = 28  # steps of the second try of a part that does not say its answer
NOT_SAID = "the model does not say the answer"
SERVES = "top1"  # of the parts a question opens, the best one acts

# Settings of the router and of the adapters before the network. They decide nothing here; they
# stay in the state hash so that a ledger keeps the hash and the files it had before entry 181.
RELATION_TAU = {"P103": 0.7835, "P30": 0.7968, "P37": 0.8281, "P495": 0.8128}
_R2 = {"r": 2, "targets": ["q_proj", "v_proj"], "layers": None, "fa": False}


@contextlib.contextmanager
def _file_lock(path: Path, exclusive: bool = True):
    """Cross-process advisory file lock via fcntl.flock on a sidecar .lock file."""
    if _FCNTL is None:
        yield
        return
    lock_path = path.with_name(f"{path.name}.lock")
    try:
        fh = lock_path.open("a+")
    except OSError:
        yield
        return
    try:
        _FCNTL.flock(fh.fileno(), _FCNTL.LOCK_EX if exclusive else _FCNTL.LOCK_SH)
        try:
            yield
        finally:
            _FCNTL.flock(fh.fileno(), _FCNTL.LOCK_UN)
    finally:
        fh.close()


_HOP_PREFIX_RE = re.compile(
    r"^(?:the answer is|it is|this is|answer:)\s+", re.IGNORECASE
)


def clean_hop_entity(answer: str) -> str:
    """Extract a clean entity string from a short hop answer for downstream `{prev}` substitution."""
    text = answer.strip().splitlines()[0].strip() if answer.strip() else ""
    text = _HOP_PREFIX_RE.sub("", text).strip()
    # If the model answered in a full sentence like "The capital of X is Velmont.",
    # keep the predicate noun phrase after the last " is " / " was " when short.
    for sep in (" is ", " was ", " are ", ": "):
        if sep in text:
            tail = text.rsplit(sep, 1)[1].strip()
            if tail and len(tail.split()) <= 5:
                text = tail
                break
    return text.strip(" .!?,;:\"'")


# built once: json.dumps with these options builds an encoder on every call
_canon = json.JSONEncoder(sort_keys=True, ensure_ascii=False, default=str).encode


def _digest_texts(texts) -> str:
    h = hashlib.sha256()
    for t in texts:
        hash_text(h, t)
    return h.hexdigest()


def _blob(record: dict | None) -> dict | None:
    return None if record is None else record_to_blob(record)


def _record(stored: dict | None) -> dict | None:
    return None if stored is None else blob_to_record(stored)


class Ledger:
    """The entries of a store, with one active entry per (subject, relation) slot.

    A write reads the fact's `teach` text once and gets its part and the part's key. The part is
    stored if, with every other part on, the model says the answer and the held-out prompts stay
    as they were; otherwise a part is trained, gets the same key and has to say the answer in the
    same way. All parts are in the model at once; for a question the part with the best key acts.

    A write whose subject is stored and whose relation the scorer cannot tell apart from
    a stored relation of that subject is not a new entry. With the same answer it adds its
    phrasing to the entry, with another answer it replaces the entry and keeps its
    phrasings (entries 96 and 104).

    Every write is kept: `writes[fid]` lists the writes an entry holds, its own first, and
    `history[fid]` the entries it superseded, oldest first. `revoke(fid)` removes a fact
    however many times it was written and brings back the entry it superseded, so removing
    an update restores the ledger as it was before the update. `retract(write_id)` removes
    one write and leaves the ledger as if that write had never happened.

    Slot decision and change happen under one lock, so commits from several threads
    have a serial order and each one decides against the state left by the one before.
    This covers threads of one process; several processes on one file are not coordinated.
    """

    def __init__(
        self,
        store,
        scorer,
        parts,
        *,
        duplicate_theta: float = 0.7501,
        slot_theta: float = 0.8985,
        kappa: float,
    ):
        if store.system != parts.system:
            raise ValueError(f"the network was trained under {parts.system!r}")
        self.store, self.scorer, self.parts = store, scorer, parts
        self.duplicate_theta, self.slot_theta = duplicate_theta, slot_theta
        self.kappa = float(kappa)
        self.entries: dict[str, dict] = {}
        self.phrasings: dict[str, list[str]] = {}
        # {entry: {phrasing: the write id that introduced it, or the entry it came from}}
        self.owners: dict[str, dict[str, str]] = {}
        self.writes: dict[str, list[dict]] = {}
        self.history: dict[str, list[dict]] = {}
        self.packed: dict[str, dict] = {}
        self._delta_digest: dict[str, str] = {}
        self.log: list[dict] = []
        self.lock = threading.RLock()

    @classmethod
    def default(cls, network, device: str = "cuda") -> Ledger:
        """An empty ledger. `network`: the file of a trained network, which names its model."""
        model_name = shape_of(network)["model"]
        if model_name not in KAPPA:
            raise ValueError(
                f"{network} writes for {model_name}, which has no divergence limit; measure"
                " it with training/calibrate.py and add it to KAPPA in relic/ledger.py"
            )
        store = Store(model_name)
        parts = Parts(store.model, store.tok, network)
        return cls(store, default_scorer(device), parts, kappa=KAPPA[model_name])

    # -- slots ------------------------------------------------------------
    def slot(self, fact: dict) -> str | None:
        """The entry that holds this fact's subject and relation, or None.

        A same-answer write needs `duplicate_theta`: merging it loses nothing stored. A
        different answer needs `slot_theta`, because replacing an entry drops a fact.
        """
        subject = normalize(fact["subject"]).strip()
        relation = key_text(fact["probe"], fact["subject"])
        best, best_score = None, float("-inf")
        for fid in sorted(self.entries):
            entry = self.entries[fid]
            names = [entry["subject"], *usable_aliases(entry.get("aliases", ()))]
            if subject not in {normalize(n).strip() for n in names}:
                continue
            prompts = [entry["probe"], *self.phrasings[fid]]
            keys = [key_text(p, entry["subject"]) for p in prompts]
            score = max(self.scorer.sims(relation, keys))
            limit = (
                self.duplicate_theta
                if self._same_answer(fid, fact)
                else self.slot_theta
            )
            if score >= limit and score > best_score:
                best, best_score = fid, score
        return best

    def _same_answer(self, fid: str, fact: dict) -> bool:
        stored = self.entries[fid]["answer"]
        return normalize(stored).strip() == normalize(fact["answer"]).strip()

    # -- bookkeeping -------------------------------------------------------
    def ids(self) -> set[str]:
        """Every id in use: active entries, their writes, and superseded entries."""
        return set(self._locations())

    def _locations(self) -> dict[str, str]:
        """{id: the active entry whose record or history holds it}."""
        out = {}
        for fid in self.entries:
            out[fid] = fid
            for w in self.writes.get(fid, []):
                out[w["fact"]["id"]] = fid
            for snap in self.history.get(fid, []):
                out[snap["entry"]["id"]] = fid
                for w in snap["writes"]:
                    out[w["fact"]["id"]] = fid
        for fid, stack in self.history.items():  # a history whose owner is not active
            for snap in stack:
                out.setdefault(snap["entry"]["id"], fid)
                for w in snap["writes"]:
                    out.setdefault(w["fact"]["id"], fid)
        return out

    def _check_new_id(self, fid: str) -> None:
        if fid in self.ids():
            raise ValueError(f"{fid}: id is held by another fact or write")

    @staticmethod
    def _check_fact(fact: dict, *more: str) -> None:
        for k in ("id", "subject", "probe", "answer", *more):
            if not isinstance(fact.get(k), str):
                raise ValueError(f"a fact needs a text under {k!r}")

    @staticmethod
    def _check_finite(record: dict) -> None:
        for ts in record["tensors"].values():
            for t in ts.values():
                if t.is_floating_point() and not bool(torch.isfinite(t).all()):
                    raise NonFiniteAdapter("non-finite part: refused")

    def _keep(self, fid: str, record: dict) -> None:
        self.packed[fid] = record
        self._delta_digest[fid] = packed_digest(record)

    def _snapshot(self, fid: str) -> dict:
        return {
            "entry": self.entries[fid],
            "phrasings": list(self.phrasings[fid]),
            "owners": dict(self.owners.get(fid, {})),
            "writes": [dict(w) for w in self.writes.get(fid, [])],
            "packed": self.packed.get(fid),
            "digest": self._delta_digest.get(fid),
        }

    def _forget(self) -> None:
        """Purge what a removed entry leaves outside the ledger: caches, the loaded keys."""
        clear = getattr(self.scorer, "clear_cache", None)
        if callable(clear):
            clear()
        self.parts.sync(self.packed, self._delta_digest)

    def _remove_active(self, fid: str) -> None:
        del self.entries[fid], self.phrasings[fid]
        for held in (self.owners, self.writes, self.packed, self._delta_digest):
            held.pop(fid, None)

    def _activate(self, snap: dict) -> str:
        entry = snap["entry"]
        fid = entry["id"]
        self.entries[fid] = entry
        self.phrasings[fid] = list(snap["phrasings"])
        self.owners[fid] = dict(snap["owners"])
        self.writes[fid] = [dict(w) for w in snap["writes"]]
        if snap["packed"] is not None:
            self._keep(fid, snap["packed"])
        return fid

    @staticmethod
    def _drop_owned_in_record(
        phrasings: list[str],
        owners: dict[str, str],
        writes: list[dict],
        removed: set[str],
    ) -> None:
        for p in list(phrasings):
            if owners.get(p, None) not in removed:
                continue
            heir = next(
                (
                    w
                    for w in writes[1:]
                    if w["fact"]["probe"] == p and w["fact"]["id"] not in removed
                ),
                None,
            )
            if heir is not None:
                owners[p] = heir["fact"]["id"]
                heir["added_phrasing"] = True
            else:
                phrasings.remove(p)
                del owners[p]

    def _drop_owned(self, removed: set[str]) -> None:
        """Remove the phrasings that the removed writes introduced, wherever they live.

        A phrasing that another remaining write of the same record also gives passes to
        that write, as it would have been added by it had the removed write never happened.
        """
        for fid in self.entries:
            owners = self.owners.setdefault(fid, {})
            self._drop_owned_in_record(
                self.phrasings[fid], owners, self.writes.get(fid, []), removed
            )
        for stack in self.history.values():
            for snap in stack:
                self._drop_owned_in_record(
                    snap["phrasings"], snap["owners"], snap["writes"], removed
                )

    def _checkpoint(self) -> dict:
        """Everything a transaction can change, to put back if it fails halfway."""

        def copy(record: dict) -> dict:
            return {
                **record,
                "phrasings": list(record["phrasings"]),
                "owners": dict(record["owners"]),
                "writes": [dict(w) for w in record["writes"]],
            }

        return {
            "entries": dict(self.entries),
            "phrasings": {k: list(v) for k, v in self.phrasings.items()},
            "owners": {k: dict(v) for k, v in self.owners.items()},
            "writes": {k: [dict(w) for w in v] for k, v in self.writes.items()},
            "history": {k: [copy(s) for s in v] for k, v in self.history.items()},
            "packed": dict(self.packed),
            "_delta_digest": dict(self._delta_digest),
            "log": list(self.log),
        }

    def _restore(self, cp: dict) -> None:
        for name, value in cp.items():
            setattr(self, name, value)
        self._forget()

    def _record(self, action: str, fid: str, **extra) -> dict:
        event = {
            "seq": len(self.log),
            "action": action,
            "entry": fid,
            **extra,
            "state_hash": self.state_hash(),
        }
        self.log.append(event)
        return event

    # -- transactions ------------------------------------------------------
    def commit(
        self,
        fact: dict,
        record: dict | None = None,
        **extra,
    ) -> dict:
        """Apply one write atomically: insert, duplicate (new phrasing) or update.

        `record` is a part with its key (Parts.write); one with a non-finite value is
        refused. `extra` goes into the log record.
        """
        with self.lock:
            self._check_fact(fact)
            fid = fact["id"]
            self._check_new_id(fid)
            if record is not None:
                if KEYED not in record["tensors"]:
                    raise ValueError("the part has no key, so nothing would open it")
                self._check_finite(record)
            old = self.slot(fact)
            if old is not None and self._same_answer(old, fact):
                added = fact["probe"] != self.entries[old]["probe"] and (
                    fact["probe"] not in self.phrasings[old]
                )
                if added:
                    self.phrasings[old].append(fact["probe"])
                    self.owners.setdefault(old, {})[fact["probe"]] = fid
                self.writes[old].append({"fact": fact, "added_phrasing": added})
                return self._record("duplicate", old, written=fid, **extra)
            kept, stack = [], []
            if old is not None:
                # the replaced entry's prompts stay as phrasings, each with its owner
                inherited = self.owners.get(old, {})
                kept = [(self.entries[old]["probe"], old)]
                kept += [(p, inherited.get(p, old)) for p in self.phrasings[old]]
                stack = self.history.pop(old, []) + [self._snapshot(old)]
                self._remove_active(old)
            kept = [(p, o) for p, o in kept if p != fact["probe"]]
            self.entries[fid] = fact
            self.phrasings[fid] = [p for p, _ in kept]
            self.owners[fid] = dict(kept)
            self.writes[fid] = [{"fact": fact, "added_phrasing": False}]
            if stack:
                self.history[fid] = stack
            if record is not None:
                self._keep(fid, record)
            if old is None:
                return self._record("insert", fid, **extra)
            return self._record("update", fid, superseded=old, **extra)

    def _revoke_active(self, fid: str) -> str | None:
        """Remove an active entry; the entry it superseded, if any, becomes active again."""
        stack = self.history.pop(fid, [])
        self._remove_active(fid)
        if not stack:
            return None
        restored = self._activate(stack.pop())
        if stack:
            self.history[restored] = stack
        return restored

    def _history_owner(self, fid: str) -> tuple[str, int] | None:
        for owner in sorted(self.history):
            for i, snap in enumerate(self.history[owner]):
                if snap["entry"]["id"] == fid:
                    return owner, i
        return None

    def _purge(self, owner: str, i: int) -> None:
        """Erase a superseded entry: its snapshot, and every phrasing its writes gave."""
        snap = self.history[owner].pop(i)
        if not self.history[owner]:
            del self.history[owner]
        self._drop_owned(
            {w["fact"]["id"] for w in snap["writes"]} | {snap["entry"]["id"]}
        )

    def revoke(self, fid: str) -> dict:
        """Remove a fact. An active entry goes with all its writes, and the entry it
        superseded comes back; a superseded entry is erased from the history, with the
        phrasings its writes gave to the entries after it."""
        with self.lock:
            t0 = time.perf_counter()
            if fid in self.entries:
                restored = self._revoke_active(fid)
                self._forget()
                seconds = round(time.perf_counter() - t0, 6)
                return self._record("revoke", fid, restored=restored, seconds=seconds)
            found = self._history_owner(fid)
            if found is None:
                raise KeyError(
                    f"{fid}: no entry or superseded entry has this id"
                    " (a duplicate write is removed with retract)"
                )
            self._purge(*found)
            self._forget()
            seconds = round(time.perf_counter() - t0, 6)
            return self._record(
                "revoke", fid, purged_from=found[0], restored=None, seconds=seconds
            )

    def _find_write(self, write_id: str):
        """(active entry, None, index) or (active entry, history index, index)."""
        for fid in sorted(self.entries):
            for k, w in enumerate(self.writes.get(fid, [])):
                if w["fact"]["id"] == write_id:
                    return fid, None, k
            for h, snap in enumerate(self.history.get(fid, [])):
                for k, w in enumerate(snap["writes"]):
                    if w["fact"]["id"] == write_id:
                        return fid, h, k
        return None

    def retract(self, write_id: str) -> dict:
        """Remove one write, as if it had never been made.

        A duplicate is dropped with the phrasings it gave, unless another write of the
        same record also gives them. The own write of an active entry is replaced by the
        next write, written again (trained when the ledger has a model), so no adapter
        trained on the retracted write survives; the own write of a superseded entry is
        replaced likewise inside the history. The last write of an entry is a revoke. A
        failure halfway leaves the ledger as it was.
        """
        with self.lock:
            t0 = time.perf_counter()
            found = self._find_write(write_id)
            if found is None:
                raise KeyError(f"{write_id}: no entry or history holds this write")
            owner, h, i = found
            cp = self._checkpoint()
            try:
                if h is None:
                    extra = self._retract_active(owner, i, write_id)
                else:
                    extra = self._retract_history(owner, h, i, write_id)
            except BaseException:
                self._restore(cp)
                raise
            self._forget()
            extra["seconds"] = round(time.perf_counter() - t0, 6)
            return self._record("retract", owner, write=write_id, **extra)

    def _replay(self, facts: list[dict], cause: str) -> tuple[str | None, list[str]]:
        """Write the facts again in order: (the write stored as an entry, rejected)."""
        stored, rejected = None, []
        for f in facts:
            event = self.write(f, cause=cause)
            if event["action"] == "reject":
                rejected.append(f["id"])
            elif stored is None and event["action"] in ("insert", "update"):
                stored = f["id"]
        return stored, rejected

    def _retract_active(self, owner: str, i: int, write_id: str) -> dict:
        ws = self.writes[owner]
        if len(ws) == 1:
            return {"mode": "last", "restored": self._revoke_active(owner)}
        if i > 0:
            ws.pop(i)
            self._drop_owned({write_id})
            return {"mode": "duplicate"}
        rest = [w["fact"] for w in ws[1:]]
        self._revoke_active(owner)
        stored, rejected = self._replay(rest, f"retract:{write_id}")
        return {"mode": "rebuilt", "rebuilt_from": stored, "rejected_replays": rejected}

    def _retract_history(self, owner: str, h: int, i: int, write_id: str) -> dict:
        snap = self.history[owner][h]
        ws = snap["writes"]
        if len(ws) == 1:
            self._purge(owner, h)
            return {"mode": "history-last"}
        if i > 0:
            ws.pop(i)
            self._drop_owned({write_id})
            return {"mode": "history-duplicate"}
        # the superseded entry is rebuilt from its next write, with a part of its own
        rejected = []
        for k, w in enumerate(ws[1:], 1):
            record = self._part(w["fact"], instead_of=owner)["packed"]
            if record is None:
                rejected.append(w["fact"]["id"])
                continue
            heir = w["fact"]
            snap["entry"] = heir
            snap["writes"] = [{"fact": heir, "added_phrasing": False}] + [
                x for x in ws[k + 1 :]
            ]
            snap["packed"], snap["digest"] = record, packed_digest(record)
            if heir["probe"] in snap["phrasings"]:  # now the entry's own prompt
                snap["phrasings"].remove(heir["probe"])
                snap["owners"].pop(heir["probe"], None)
            self._drop_owned({write_id, *rejected})
            return {
                "mode": "history-rebuilt",
                "rebuilt_from": heir["id"],
                "rejected_replays": rejected,
            }
        self._purge(owner, h)
        return {"mode": "history-last", "rejected_replays": rejected}

    # -- writing a part ----------------------------------------------------
    def _rewrites(self, fact: dict) -> list[str]:
        return training.rewrites(self.store, fact)

    def _part(self, fact: dict, instead_of: str | None = None) -> dict:
        """The fact's part: written by the network if it holds, else trained.

        Not trained if the key is at fault: it stays shut, or another entry's part acts.
        `instead_of`: the active entry that is off while the part is checked.
        """
        out = self._written(fact, instead_of)
        if out["packed"] is not None or "key" in out["rejected_rungs"]:
            return out
        trained = self._trained(fact, key_of(out["record"]), instead_of)
        for k in ("tried", "rejected_rungs"):
            trained[k] = {**out[k], **trained[k]}
        return trained

    def _written(self, fact: dict, instead_of: str | None) -> dict:
        """Rung H: one pass of the network, checked the way the part will be served."""
        store, record = self.store, self.parts.write(fact["teach"])
        out = {"packed": None, "tried": {}, "rejected_rungs": {}, "record": record}
        own, *others = (
            store.encode(q)[None] for q in (fact["probe"], *HELDOUT_CANARIES)
        )
        if not self.parts.opens(record, [own])[0]:  # training cannot mend the key
            out["rejected_rungs"][
                "key"
            ] = "the key stays shut for the fact's own prompt"
            return out
        fid, digest = fact["id"], packed_digest(record)
        kld = 0.0  # a prompt that opens nothing runs through the unmodified model
        if any(self.parts.opens(record, others, keep=True)):
            base = store.base_logits(HELDOUT_CANARIES)
            with self.parts.on({fid: record}, {fid: digest}):
                kld = store.divergence(base, HELDOUT_CANARIES)
        out["tried"]["H"] = kld
        if not kld <= self.kappa:
            out["rejected_rungs"]["H"] = "divergence"
            return out
        if not self._says(record, fact, instead_of):
            out["rejected_rungs"]["H"] = NOT_SAID
            best = self.parts.opened[0][:1]
            if best and best[0] != fid:  # a trained part would get the same key, and lose
                out["rejected_rungs"]["key"] = (
                    f"the key of {best[0]} scores higher on the fact's own prompt"
                )
            return out
        return {**out, "packed": record, "rung": "H", "kld": kld, "seed": None}

    def _trained(self, fact: dict, key: tuple, instead_of: str | None) -> dict:
        """Train the rungs in order; the first finite part under `kappa` that, with `key` and
        among the other parts, says its answer is kept.

        A part of the first rung that does not say it is trained once more, longer.
        """
        short = training.fact_pairs(fact)
        full = training.all_pairs(fact, self._rewrites(fact))
        out = {"packed": None, "tried": {}, "rejected_rungs": {}}
        for name, seed, weight, rewritten in LADDER:
            pairs = full if rewritten else short
            tries = [(name, self.store.steps)]
            tries += [("A1_S28", LONGER)] if name == "A1" else []
            for rung, steps in tries:
                record = self._rung(out, rung, pairs, seed, weight, steps)
                if record is None:
                    break
                record = with_key(record, *key)
                if self._says(record, fact, instead_of):
                    out.update(packed=record, rung=rung, seed=seed)
                    return {**out, "kld": out["tried"][rung]}
                out["rejected_rungs"][rung] = NOT_SAID
        return out

    def _rung(self, out, name, pairs, seed, weight, steps) -> dict | None:
        """One trained part if it is finite and under `kappa`; `out` notes how it went."""
        store = self.store
        try:
            record = training.train_part(store, pairs, seed, weight, steps)
            self._check_finite(record)
        except NonFiniteAdapter:
            out["rejected_rungs"][name] = "non-finite part"
            return None
        base = store.base_logits(HELDOUT_CANARIES)
        with store.holding(unpack_delta(record)):
            kld = out["tried"][name] = store.divergence(base, HELDOUT_CANARIES)
        return record if kld <= self.kappa else None  # NaN is rejected as well

    def _says(self, record: dict, fact: dict, instead_of: str | None) -> bool:
        """Whether the model says the answer with the part served among all the others."""
        fid = fact["id"]
        digests = {k: v for k, v in self._delta_digest.items() if k != instead_of}
        digests[fid] = packed_digest(record)
        with self.parts.on(ChainMap({fid: record}, self.packed), digests):
            said = self.store.answer(fact["probe"], max_new_tokens=32)
        return word_hit(said, fact["answer"])

    def _disturbed(self, fact: dict, record: dict, instead_of: str | None) -> list[str]:
        """The stored facts that said their answer before this part and do not with it.

        Only the entries whose name is this fact's, or one word away from it, are asked,
        and only if the new key opens for their prompt.
        """
        near = [
            fid
            for fid in sorted(self.entries)
            if fid != instead_of
            and fid in self.packed
            and one_word_apart(self.entries[fid]["subject"], fact["subject"])
        ]
        prompts = [self.store.encode(self.entries[f]["probe"])[None] for f in near]
        opens = self.parts.opens(record, prompts) if near else []
        near = [f for f, opened in zip(near, opens) if opened]
        old = {k: v for k, v in self._delta_digest.items() if k != instead_of}
        new = {**old, fact["id"]: packed_digest(record)}
        held = ChainMap({fact["id"]: record}, self.packed)

        def silent(digests):
            with self.parts.on(held, digests):
                said = {
                    f: self.store.answer(self.entries[f]["probe"], max_new_tokens=32)
                    for f in near
                }
            return {f for f in near if not word_hit(said[f], self.entries[f]["answer"])}

        return sorted(silent(new) - silent(old)) if near else []

    def write(self, fact: dict, **extra) -> dict:
        """Write a fact. If neither the network's part nor a trained one holds, nothing is
        stored and the log records the rejection, with the reason of each try. `extra` goes
        into the log record.

        The record of a stored write names the facts it `disturbs`: they said their answer
        before it and no longer do. That of a repeated fact says whether the entry's key
        `opens` for the new wording; if not, a question worded so does not reach the fact.
        """
        with self.lock:
            t0 = time.perf_counter()
            self._check_fact(fact, "teach")
            self._check_new_id(fact["id"])
            old = self.slot(fact)
            if old is not None and self._same_answer(old, fact):
                # the entry keeps its key, which has not read this wording
                record = self.packed.get(old)
                asked = [self.store.encode(fact["probe"])[None]]
                opens = record is not None and self.parts.opens(record, asked)[0]
                seconds = round(time.perf_counter() - t0, 3)
                return self.commit(fact, opens=opens, seconds=seconds, **extra)
            out = self._part(fact, instead_of=old)
            seconds = round(time.perf_counter() - t0, 3)
            info = {"tried": out["tried"], "rejected_rungs": out["rejected_rungs"]}
            if out["packed"] is None:
                return self._record(
                    "reject", fact["id"], **info, seconds=seconds, **extra
                )
            disturbs = self._disturbed(fact, out["packed"], old)
            seconds = round(time.perf_counter() - t0, 3)
            return self.commit(
                fact,
                out["packed"],
                disturbs=disturbs,
                rung=out["rung"],
                kld=out["kld"],
                seed=out["seed"],
                **info,
                seconds=seconds,
                **extra,
            )

    # -- reads -------------------------------------------------------------
    def ask(self, query: str, history=()) -> dict:
        """The answer, and the entry whose part gave it (none: the unmodified model).

        Every part is on and the keys choose. `entry` is the opened part with the highest score,
        the only one that acts; `entries` are all that opened. `history` holds the earlier
        user turns; a pronoun in the query is resolved against them, and the model sees the
        resolved question.
        """
        with self.lock:
            query = resolve_reference(query, history)
            with self.parts.on(self.packed, self._delta_digest) as parts:
                answer = self.store.answer(query)
                opened, scores = list(parts.opened[0]), parts.scores
        if scores is None:
            return {"answer": answer, "entry": None, "entries": [], "score": 0.0}
        return {
            "answer": answer,
            "entry": opened[0] if opened else None,
            "entries": opened,
            "score": float(scores[0].max()),
        }

    def ask_multihop(self, hops: list[str], history=()) -> dict:
        """One question per hop, each answered by the parts that its own text opens.

        Each hop template after the first may contain ``{prev}`` (substituted with the
        cleaned answer entity of the previous hop) or refer via pronouns resolved from
        the accumulated hop history.
        """
        if not hops:
            raise ValueError("hops must be non-empty")
        running_history = list(history)
        trace: list[dict] = []
        prev_entity = ""
        for idx, template in enumerate(hops):
            q = (
                template.replace("{prev}", prev_entity)
                if idx > 0 and "{prev}" in template
                else template
            )
            res = self.ask(q, history=running_history)
            entity = clean_hop_entity(res["answer"])
            trace.append(
                {
                    "hop": idx + 1,
                    "query": q,
                    "entry": res["entry"],
                    "score": res["score"],
                    "answer": res["answer"],
                    "entity": entity,
                }
            )
            prev_entity = entity or res["answer"].strip()
            running_history.append(q)
            if prev_entity:
                running_history.append(prev_entity)
        return {
            "answer": trace[-1]["answer"],
            "entries": [t["entry"] for t in trace],
            "hops": trace,
        }

    # -- the state ---------------------------------------------------------
    def _config(self) -> list[str]:
        """What outside the entries decides how the ledger behaves, except two things,
        so that older files still open: the serving rule (`SERVES`, in the file) and the
        sentences a trained part has seen before a question (`training.BEFORE`)."""
        st, same = self.store, self.duplicate_theta
        out = ["state-hash-v2", st.base_hash, str(st.revision), ""]
        out += [repr(same), repr(self.slot_theta), repr(same)]
        out += [f"{r}={t!r}" for r, t in sorted(RELATION_TAU.items())]
        out += [f"kappa={self.kappa!r}", "keep_history=True"]
        out += [_canon(LADDER), _canon(_R2), f"b_mult={B_MULT}"]
        out += [f"steps={st.steps!r}", f"lr={st.lr!r}"]
        fields = ("train_system", "anchor_system", "system")
        out += [f"{k}={st.system!r}" for k in fields]
        out += [_digest_texts(HELDOUT_CANARIES), _digest_texts(st.kl_prompts)]
        out += ["adapter_mode=hypernetwork", f"network={self.parts.sha256}"]
        return [*out, "check=True", f"klod={training.ALPHA!r}|hinge_first_ce_tail"]

    @staticmethod
    def _hash_record(h, fid, entry, phrasings, owners, writes, digest) -> None:
        text = _canon(entry)
        out = [fid, text, str(len(phrasings))]
        for p in sorted(phrasings):
            out += [p, str(owners.get(p))]
        out.append(str(len(writes)))
        for w in sorted(writes, key=lambda w: w["fact"]["id"]):
            same = w["fact"] is entry
            out += [text if same else _canon(w["fact"]), str(w["added_phrasing"])]
        out.append(digest or "")
        h.update(b"".join(map(framed, out)))

    def state_hash(self) -> str:
        """A function of the state: the configuration, and each entry with its writes,
        phrasings, part and the entries it superseded.

        A part is hashed once when it is committed; hashing every tensor of a large
        ledger on each commit would make a commit linear in its size.
        """
        h = hashlib.sha256()
        for s in self._config():
            hash_text(h, s)
        for fid in sorted(self.entries):
            self._hash_record(
                h,
                fid,
                self.entries[fid],
                self.phrasings.get(fid, []),
                self.owners.get(fid, {}),
                self.writes.get(fid, []),
                self._delta_digest.get(fid),
            )
            stack = self.history.get(fid, [])
            hash_text(h, f"history:{len(stack)}")
            for snap in stack:
                fields = ("entry", "phrasings", "owners", "writes", "digest")
                self._hash_record(h, snap["entry"]["id"], *(snap[k] for k in fields))
        return h.hexdigest()

    # -- files -------------------------------------------------------------
    def save(self, path) -> None:
        """Write the state to a new file and rename it: a crash leaves the old file whole."""
        path = Path(path)
        tmp = path.with_name(f"{path.name}.tmp")
        with self.lock, _file_lock(path, exclusive=True):
            state = {
                "format": 2,
                "config": self.config(),
                "entries": self.entries,
                "phrasings": self.phrasings,
                "owners": self.owners,
                "writes": self.writes,
                "history": {
                    fid: [{**snap, "packed": _blob(snap["packed"])} for snap in stack]
                    for fid, stack in self.history.items()
                },
                "packed": {fid: _blob(p) for fid, p in self.packed.items()},
                "log": self.log,
                "state_hash": self.state_hash(),
            }
            with tmp.open("wb") as f:
                torch.save(state, f)
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp, path)

    def config(self) -> dict:
        """The settings a ledger is built with, written into its file (Ledger.from_file)."""
        return {
            "duplicate_theta": self.duplicate_theta,
            "slot_theta": self.slot_theta,
            "kappa": self.kappa,
            "network": self.parts.sha256,
            "serves": SERVES,  # not in the state hash: older files still open
        }

    @classmethod
    def from_file(cls, path, store, scorer, parts) -> Ledger:
        """The ledger a file was written by: its settings, then its state."""
        path = Path(path)
        with _file_lock(path, exclusive=False):
            state = cls._read(path)
        cfg = state.get("config", {})
        if cfg.get("network") is None:
            raise ValueError(f"{path}: from before the network; see archive/relic/")
        if cfg["network"] != parts.sha256:
            raise ValueError(f"{path}: written by another network, {cfg['network']}")
        ledger = cls(
            store,
            scorer,
            parts,
            duplicate_theta=cfg["duplicate_theta"],
            slot_theta=cfg["slot_theta"],
            kappa=cfg["kappa"],
        )
        ledger.load(path, state)
        return ledger

    @staticmethod
    def _read(path) -> dict:
        # weights_only: a file from elsewhere cannot run code before its hash is checked
        return torch.load(path, map_location="cpu", weights_only=True)

    def load(self, path, state: dict | None = None) -> None:
        """Take over the state of a file; on any fault the ledger stays as it was."""
        state = self._read(path) if state is None else state
        if state.get("format") != 2:
            raise ValueError(f"{path}: unknown state format {state.get('format')!r}")
        if "serves" not in state.get("config", {}):
            warnings.warn(
                f"{path}: written when all the parts a question opened added up; now only"
                " the best one acts, so some answers may differ",
                UserWarning,
                stacklevel=2,
            )
        with self.lock:
            cp = self._checkpoint()
            try:
                for name in ("entries", "phrasings", "owners", "writes", "log"):
                    setattr(self, name, state[name])
                self.packed, self._delta_digest = {}, {}
                for fid, stored in state["packed"].items():
                    self._keep(fid, _record(stored))
                self.history = {
                    fid: [{**snap, "packed": _record(snap["packed"])} for snap in stack]
                    for fid, stack in state["history"].items()
                }
                for snap in (s for stack in self.history.values() for s in stack):
                    held = snap["packed"]
                    snap["digest"] = None if held is None else packed_digest(held)
                if self.state_hash() != state["state_hash"]:
                    raise ValueError(f"{path}: state hash does not match its contents")
                self._forget()
            except BaseException:
                self._restore(cp)
                raise
