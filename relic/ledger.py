"""Transactional delta store (slice-1, docs/LIVING_MODEL_SLICE_PREREG.md).

Each fact -> one LoRA delta trained from the same frozen base; the live state is the
sum of the active deltas in id order, materialised into a fixed-capacity adapter.
`revoke` drops a delta and rebuilds; `state_hash` is the pure function of the active
set (identifier, note, routing key and delta of each entry, plus the router
configuration), so revoking the last addition restores the recorded pre-add hash exactly.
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
from collections import ChainMap, OrderedDict
from collections.abc import MutableMapping
from pathlib import Path

try:
    import fcntl as _FCNTL
except ImportError:  # pragma: no cover - Windows
    _FCNTL = None

import numpy as np
import torch

from relic.adapters import (
    B_MULT,
    KEYED,
    LADDER,
    R2,
    REWRITE_SYSTEM,
    REWRITE_USER,
    NonFiniteAdapter,
    blob_to_record,
    fact_pairs,
    pack_delta,
    pad,
    parse_rewrites,
    record_to_blob,
    train_adapter_packed,
    trim_rank,
    unpack_delta,
)
from relic.hypernetwork import Parts, key_of, with_key
from relic.metrics import sym_kl, word_hit
from relic.model import chat, chat_batch, load_model, make_lora
from relic.router import (
    RouterV7,
    TwoStageRouter,
    key_text,
    normalize,
    resolve_reference,
    resolve_reference_independent,
    usable_aliases,
)
from relic.router_index import SubjectIndex, normalize_v2
from relic.serving import SYSTEM, base_answer, serve_expert

R = 16  # rank per fact
CAP = 64  # capacity of the merged adapter, in facts; routed serving has no such limit
CANARIES = ["What is the capital of France?", "What is 7 times 8?"]
# never trained on, unlike CANARIES: the anchors understate an adapter's effect 17-fold (SS69)
HELDOUT_CANARIES = [
    "What is the capital of Japan?",
    "Who wrote Romeo and Juliet?",
    "What is the boiling point of water in Celsius?",
    "How many continents are there?",
    "What is the largest planet in the solar system?",
    "Who painted the Mona Lisa?",
    "What is the chemical symbol for gold?",
    "In which year did World War II end?",
    "What language is spoken in Brazil?",
    "What is the square root of 81?",
    "What is 12 plus 15?",
    "What is 9 times 6?",
    "What is 100 divided by 4?",
    "Is 17 a prime number?",
    "Translate 'thank you' into Spanish.",
    "Give a synonym for 'happy'.",
    "What is the opposite of 'cold'?",
    "Write one sentence about the ocean.",
    "List three primary colors.",
    "What day comes after Monday?",
    "What is the currency of the United Kingdom?",
    "Which organ pumps blood through the body?",
    "What gas do plants absorb from the air?",
    "How many legs does a spider have?",
    "What is the freezing point of water in Fahrenheit?",
    "Who developed the theory of relativity?",
    "What is the tallest mountain on Earth?",
    "Which ocean is the largest?",
    "What is the main language of Germany?",
    "Name a programming language.",
    "What does CPU stand for?",
    "What is the past tense of 'go'?",
    "How many minutes are in an hour?",
    "What is the capital of Canada?",
    "Türkiye'nin başkenti neresidir?",
    "Quelle est la capitale de l'Italie ?",
    "Wie viele Tage hat eine Woche?",
    "¿Cuál es el color del cielo?",
    "Summarize: The cat sat on the mat.",
    "Answer yes or no: is the sun a star?",
]
# p99 of held-out divergence over stored adapters on Qwen2.5-1.5B (SS69); calibrate per model (SS98)
KAPPA = 0.968
# p99 of held-out divergence over n=300 balanced benign KLOD(alpha=0.99, hinge_first_ce_tail) adapters
# under unified "Answer briefly." prompts on Qwen2.5-1.5B (E169, promoted in E172)
KAPPA_VNEXT = 1.0293
DEFAULT_ADAPTER_MODE = "vnext_klod"

PROMPT_FIELDS = ("train_system", "anchor_system", "system")
# The prompts of every record up to entry 159: training pairs without a system message
# (Qwen's template then adds its default one), the KL anchor and the divergence check under
# a Turkish instruction, serving under "Answer briefly.".
LEGACY_PROMPTS = {
    "train_system": None,
    "anchor_system": "Kısa ve net cevap ver.",
    "system": "Answer briefly.",
}


def use_prompts(store, prompts: dict):
    """Set the store's system prompts, e.g. LEGACY_PROMPTS to reproduce an old entry."""
    unknown = set(prompts) - set(PROMPT_FIELDS)
    if unknown:
        raise ValueError(f"unknown prompt fields: {sorted(unknown)}")
    for k, v in prompts.items():
        setattr(store, k, v)
    return store


def chat_messages(system: str | None, *turns: dict) -> list[dict]:
    head = [] if system is None else [{"role": "system", "content": system}]
    return head + list(turns)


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


class _PackedDeltaMap(MutableMapping):
    """Lazy LRU-cached adapter view backed by `Ledger.packed` (23x lower RAM).

    Keeps full `dict`-like semantics for callers and tests (`fid in store.deltas`,
    `store.deltas[fid]`, `len`, `pop`) while unpacking only the active working set
    (default 64 entries) on demand instead of holding 8.7 MB padded fp32 tensors per fact.
    """

    def __init__(self, packed: dict[str, dict], maxsize: int = 64) -> None:
        self._packed = packed
        self._overrides: dict[str, dict] = {}
        self._maxsize = maxsize
        self._narrow_cache: OrderedDict[str, dict] = OrderedDict()

    def rebind(self, packed: dict[str, dict]) -> None:
        self._packed = packed
        self._overrides.clear()
        self._narrow_cache.clear()

    def clear_cache(self, fid: str | None = None) -> None:
        if fid is None:
            self._narrow_cache.clear()
        else:
            self._narrow_cache.pop(fid, None)

    def get_narrow(self, fid: str) -> dict:
        if fid in self._overrides:
            return self._overrides[fid]
        if fid not in self._packed:
            raise KeyError(fid)
        cached = self._narrow_cache.get(fid)
        if cached is not None:
            self._narrow_cache.move_to_end(fid)
            return cached
        unpacked = unpack_delta(self._packed[fid])
        self._narrow_cache[fid] = unpacked
        self._narrow_cache.move_to_end(fid)
        while len(self._narrow_cache) > self._maxsize:
            self._narrow_cache.popitem(last=False)
        return unpacked

    def __getitem__(self, fid: str) -> dict:
        if fid in self._overrides:
            return self._overrides[fid]
        return pad(self.get_narrow(fid))

    def __setitem__(self, fid: str, value: dict) -> None:
        self._overrides[fid] = value
        self._narrow_cache.pop(fid, None)

    def __delitem__(self, fid: str) -> None:
        removed = False
        if fid in self._overrides:
            del self._overrides[fid]
            removed = True
        if fid in self._packed:
            del self._packed[fid]
            removed = True
        self._narrow_cache.pop(fid, None)
        if not removed:
            raise KeyError(fid)

    def __iter__(self):
        seen = set()
        for k in self._packed:
            seen.add(k)
            yield k
        for k in self._overrides:
            if k not in seen:
                yield k

    def __len__(self) -> int:
        return len(set(self._packed) | set(self._overrides))

    def __contains__(self, fid: object) -> bool:
        return fid in self._packed or fid in self._overrides

    def clear(self) -> None:
        self._overrides.clear()
        self._narrow_cache.clear()


class DeltaStore:
    # one system prompt for training, the anchor, the divergence check and serving; class
    # attributes, so stores built with __new__ have them too (use_prompts overrides them)
    train_system: str | None = SYSTEM
    anchor_system: str | None = SYSTEM
    system: str = SYSTEM
    revision: str | None = None

    def __init__(
        self,
        model_name: str,
        lr: float = 3e-4,
        steps: int = 16,
        seed: int = 0,
        kl_lambda: float = 1.0,
        tau: float = 0.0,
        kl_prompts=None,
        capacity: int = CAP,
        target_modules: list[str] | None = None,
        layers_to_transform: list[int] | None = None,
        load_in_4bit: bool = False,
        adapter_mode: str = "legacy",
    ):
        self.model_name, self.lr, self.steps, self.seed = model_name, lr, steps, seed
        self.kl_lambda = kl_lambda
        self.tau = tau
        self.kl_prompts = list(CANARIES if kl_prompts is None else kl_prompts)
        self._base_logits: list | None = None
        self.adapter_mode = adapter_mode
        self.tok, base = (
            load_model(model_name, load_in_4bit=True)
            if load_in_4bit
            else load_model(model_name)
        )
        # routed serving activates one delta at a time and needs capacity 1; spare slots
        # hold zeros, which change no output but cost every forward pass their width
        self.capacity = capacity
        if (
            target_modules is None
            and layers_to_transform is None
            and adapter_mode in ("vnext_klod", "vnext_ntkl")
        ):
            from relic.adapter_vnext import depth_down_proj_spec

            spec = depth_down_proj_spec(base, r=2)
            target_modules = list(spec["targets"])
            layers_to_transform = list(spec["layers"])
        self.target_modules = target_modules
        self.layers_to_transform = layers_to_transform
        if target_modules is None and layers_to_transform is None:
            self.model = make_lora(base, r=capacity * R)
        else:
            self.model = make_lora(
                base,
                r=capacity * R,
                target_modules=target_modules,
                layers_to_transform=layers_to_transform,
            )
        self.deltas: dict[str, dict] = {}
        self.keys: dict[str, str] = {}
        self.notes: dict[str, str] = {}
        self.key_vecs: dict[str, torch.Tensor] = {}
        # encoder, threshold and any other router setting that decides routing; set by
        # the caller, hashed into the state
        self.router_config = ""
        self.revision = getattr(getattr(base, "config", None), "_commit_hash", None)
        if self.revision is None:
            warnings.warn(
                f"{model_name}: the model revision is unknown (no config._commit_hash),"
                " so the state hash cannot tell two revisions of these weights apart",
                UserWarning,
                stacklevel=2,
            )
        # the hash of stores saved before the model revision was hashed (format 1)
        self.legacy_base_hash = hashlib.sha256(
            f"{model_name}|r{R}|cap{capacity}".encode()
        ).hexdigest()
        base_tag = f"{model_name}|r{R}|cap{capacity}|rev={self.revision}"
        if target_modules is not None or layers_to_transform is not None:
            base_tag += f"|targets={target_modules}|layers={layers_to_transform}"
        self.base_hash = hashlib.sha256(base_tag.encode()).hexdigest()
        self._zero()

    # -- state ------------------------------------------------------------
    def _get_lora_params(self) -> dict[str, torch.nn.Parameter]:
        """The slots that serving fills; an adapter in training (`__train*`) is not one."""
        cache = getattr(self, "_lora_params_cache", None)
        if cache is None or cache[0] is not self.model:
            params = {
                n: p
                for n, p in self.model.named_parameters()
                if "lora_" in n and ".__train" not in n
            }
            cache = self._lora_params_cache = (self.model, params)
        return cache[1]

    def _zero(self) -> None:
        with torch.no_grad():
            for p in self._get_lora_params().values():
                p.zero_()
        self._is_zeroed = True
        self._loaded = None

    def materialize(self) -> None:
        if not self.deltas or len(self.deltas) > self.capacity:
            if not getattr(self, "_is_zeroed", False):
                self._zero()
            return
        get = getattr(self.deltas, "get_narrow", self.deltas.__getitem__)
        parts = [(fid, get(fid)) for fid in sorted(self.deltas)]
        # the part itself, not its id(): a freed part's id goes to the next one
        loaded = getattr(self, "_loaded", None)
        if len(parts) == 1 and loaded is not None:
            if loaded[0] == parts[0][0] and loaded[1] is parts[0][1]:
                return
        self._zero()
        self._is_zeroed = False
        params = self._get_lora_params()
        with torch.no_grad():
            for idx, (_, delta) in enumerate(parts):
                for n, ab in delta.items():
                    r = ab["A"].shape[0]
                    params[n][idx * R : idx * R + r].copy_(ab["A"])
                    b = params[n.replace("lora_A", "lora_B")]
                    b[:, idx * R : idx * R + r].copy_(ab["B"])
        self._loaded = parts[0] if len(parts) == 1 else None

    def state_hash(self) -> str:
        h = hashlib.sha256(self.base_hash.encode())

        # length-prefixed, so field boundaries are unambiguous
        def text(s: str) -> None:
            b = s.encode()
            h.update(f"{len(b)}:".encode() + b)

        text(self.router_config)
        for fid in sorted(set(self.deltas) | set(self.keys) | set(self.notes)):
            text(fid)
            text(self.notes.get(fid, ""))
            text(self.keys.get(fid, ""))
            delta = self.deltas.get(fid, {})
            text(str(len(delta)))
            for n in sorted(delta):
                for t in (delta[n]["A"], delta[n]["B"]):
                    h.update(t.float().contiguous().numpy().tobytes())
        return h.hexdigest()

    # -- transactions -----------------------------------------------------
    def _encode_anchor(self, q: str) -> torch.Tensor:
        ids = self.tok.apply_chat_template(
            chat_messages(self.anchor_system, {"role": "user", "content": q}),
            add_generation_prompt=True,
            return_tensors="pt",
        )
        ids = ids["input_ids"] if hasattr(ids, "keys") else ids
        return ids[0] if ids.dim() == 2 else ids

    def _logits(self, model, q: str) -> torch.Tensor:
        ids = self._encode_anchor(q).unsqueeze(0).to(model.device)
        return model(input_ids=ids).logits[0, -1].float()

    def _logits_batch(self, model, prompts, batch_size: int = 16) -> list[torch.Tensor]:
        """Batched last-token logits equivalent to calling `_logits` per prompt."""
        prompts = list(prompts)
        if len(prompts) <= 1:
            return [self._logits(model, q) for q in prompts]
        pad_id = getattr(self.tok, "pad_token_id", None)
        if pad_id is None:
            pad_id = getattr(self.tok, "eos_token_id", None)
        if pad_id is None:
            pad_id = 0
        encoded = [self._encode_anchor(q) for q in prompts]
        out: list[torch.Tensor] = []
        for start in range(0, len(encoded), batch_size):
            chunk = encoded[start : start + batch_size]
            lengths = [int(t.numel()) for t in chunk]
            max_len = max(lengths)
            batch_ids = torch.full(
                (len(chunk), max_len), int(pad_id), dtype=chunk[0].dtype
            )
            mask = torch.zeros((len(chunk), max_len), dtype=torch.long)
            for i, (t, length) in enumerate(zip(chunk, lengths)):
                batch_ids[i, :length] = t
                mask[i, :length] = 1
            batch_ids = batch_ids.to(model.device)
            mask = mask.to(model.device)
            try:
                logits = model(input_ids=batch_ids, attention_mask=mask).logits
            except TypeError:
                return [self._logits(model, q) for q in prompts]
            row_idx = torch.arange(len(chunk), device=logits.device)
            pos_idx = torch.tensor([n - 1 for n in lengths], device=logits.device)
            picked = logits[row_idx, pos_idx].float()
            out.extend(picked[i] for i in range(len(chunk)))
        return out

    def _pad_id(self) -> int:
        pad_id = getattr(self.tok, "pad_token_id", None)
        if pad_id is None:
            pad_id = getattr(self.tok, "eos_token_id", None)
        return 0 if pad_id is None else int(pad_id)

    def _prepare_anchor_batch(
        self, prompts, device
    ) -> tuple[torch.Tensor, torch.Tensor, list[int]]:
        encoded = [self._encode_anchor(q) for q in prompts]
        lengths = [int(t.numel()) for t in encoded]
        max_len = max(lengths)
        batch_ids = torch.full(
            (len(encoded), max_len), self._pad_id(), dtype=encoded[0].dtype
        )
        mask = torch.zeros((len(encoded), max_len), dtype=torch.long)
        for i, (t, length) in enumerate(zip(encoded, lengths)):
            batch_ids[i, :length] = t
            mask[i, :length] = 1
        return batch_ids.to(device), mask.to(device), lengths

    def _logits_prepared(
        self, model, prepared: tuple[torch.Tensor, torch.Tensor, list[int]]
    ) -> list[torch.Tensor]:
        batch_ids, mask, lengths = prepared
        logits = model(input_ids=batch_ids, attention_mask=mask).logits
        row_idx = torch.arange(len(lengths), device=logits.device)
        pos_idx = torch.tensor([n - 1 for n in lengths], device=logits.device)
        picked = logits[row_idx, pos_idx].float()
        return [picked[i] for i in range(len(lengths))]

    def _prepare_pair_single(
        self, user: str, assistant: str, device
    ) -> tuple[torch.Tensor, torch.Tensor]:
        turns = (
            {"role": "user", "content": user},
            {"role": "assistant", "content": assistant},
        )
        prompt = self.tok.apply_chat_template(
            chat_messages(self.train_system, *turns[:1]),
            add_generation_prompt=True,
            return_tensors="pt",
        )
        full = self.tok.apply_chat_template(
            chat_messages(self.train_system, *turns), return_tensors="pt"
        )
        pid = prompt["input_ids"] if hasattr(prompt, "keys") else prompt
        fid = full["input_ids"] if hasattr(full, "keys") else full
        fid = fid.to(device)
        labels = fid.clone()
        labels[:, : pid.shape[1]] = -100
        return fid, labels

    def _prepare_pair_batch(
        self, pairs, device
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        seqs, prompt_lens = [], []
        for user, assistant in pairs:
            turns = (
                {"role": "user", "content": user},
                {"role": "assistant", "content": assistant},
            )
            prompt = self.tok.apply_chat_template(
                chat_messages(self.train_system, *turns[:1]),
                add_generation_prompt=True,
                return_tensors="pt",
            )
            full = self.tok.apply_chat_template(
                chat_messages(self.train_system, *turns), return_tensors="pt"
            )
            pid = prompt["input_ids"] if hasattr(prompt, "keys") else prompt
            fid = full["input_ids"] if hasattr(full, "keys") else full
            seqs.append(fid[0] if fid.dim() == 2 else fid)
            prompt_lens.append(int(pid.shape[-1]))
        max_len = max(int(s.numel()) for s in seqs)
        batch_ids = torch.full(
            (len(seqs), max_len), self._pad_id(), dtype=seqs[0].dtype
        )
        mask = torch.zeros((len(seqs), max_len), dtype=torch.long)
        labels = torch.full((len(seqs), max_len), -100, dtype=torch.long)
        for i, (s, plen) in enumerate(zip(seqs, prompt_lens)):
            slen = int(s.numel())
            batch_ids[i, :slen] = s
            mask[i, :slen] = 1
            labels[i, plen:slen] = s[plen:slen]
        return batch_ids.to(device), mask.to(device), labels.to(device)

    @staticmethod
    def _forward_kl(
        cur_logits: torch.Tensor, base_logits: torch.Tensor
    ) -> torch.Tensor:
        """NaN-safe forward KL D_KL(p_base || p_cur) computed strictly in log-space."""
        log_pc = torch.log_softmax(cur_logits, -1)
        log_pb = torch.log_softmax(base_logits.to(cur_logits.device), -1)
        return (log_pb.exp() * (log_pb - log_pc)).sum()

    def _batch_step(self, model, opt, pairs, pre_batch=None, pre_kl=None) -> None:
        """One gradient step over all training pairs and KL anchors batched together."""
        if not pairs and pre_batch is None:
            return
        batch_ids, mask, labels = (
            pre_batch
            if pre_batch is not None
            else self._prepare_pair_batch(pairs, model.device)
        )
        out = model(input_ids=batch_ids, attention_mask=mask, labels=labels)
        loss = out.loss
        if self.kl_lambda and self._base_logits is not None and self.kl_prompts:
            cur = (
                self._logits_prepared(model, pre_kl)
                if pre_kl is not None
                else self._logits_batch(model, self.kl_prompts)
            )
            kl = sum(
                self._forward_kl(c_log, b_log)
                for c_log, b_log in zip(cur, self._base_logits)
            )
            loss = loss + self.kl_lambda * kl / len(self.kl_prompts)
        loss.backward()
        opt.step()
        opt.zero_grad()

    def _pair_step_prepared(
        self, model, opt, fid: torch.Tensor, labels: torch.Tensor, pre_kl=None
    ) -> None:
        out = model(input_ids=fid, labels=labels)
        loss = out.loss
        if self.kl_lambda and self._base_logits is not None and self.kl_prompts:
            cur = (
                self._logits_prepared(model, pre_kl)
                if pre_kl is not None
                else [self._logits(model, q) for q in self.kl_prompts]
            )
            kl = sum(
                self._forward_kl(c_log, b_log)
                for c_log, b_log in zip(cur, self._base_logits)
            )
            loss = loss + self.kl_lambda * kl / len(self.kl_prompts)
        loss.backward()
        opt.step()
        opt.zero_grad()

    def _pair_step(self, model, opt, user: str, assistant: str) -> None:
        fid, labels = self._prepare_pair_single(user, assistant, model.device)
        self._pair_step_prepared(model, opt, fid, labels)

    def _train_delta(self, pairs) -> dict:
        # the store model is parked on CPU while a candidate trains: peak memory halves
        orig_dev = next(self.model.parameters()).device
        self.model.to("cpu")
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        try:
            return self._train_candidate(pairs)
        finally:
            self.model.to(orig_dev)

    def _train_candidate(self, pairs) -> dict:
        base = load_model(self.model_name)[1]
        m = make_lora(base, r=R)
        opt = torch.optim.AdamW(
            [p for p in m.parameters() if p.requires_grad], lr=self.lr
        )
        with torch.no_grad():
            m.eval()
            self._base_logits = [self._logits(m, q) for q in self.kl_prompts]
        m.train()
        for _ in range(self.steps):
            for user, assistant in pairs:
                self._pair_step(m, opt, user, assistant)
        self._base_logits = None
        delta: dict = {}
        for n, p in dict(m.named_parameters()).items():
            if "lora_A" in n:
                delta[n] = {"A": p.detach().float().cpu().clone()}
        for n, p in dict(m.named_parameters()).items():
            if "lora_B" in n:
                delta[n.replace("lora_B", "lora_A")]["B"] = (
                    p.detach().float().cpu().clone()
                )
        del m, base
        torch.cuda.empty_cache()
        return delta

    @torch.no_grad()
    def embed(self, text: str) -> torch.Tensor:
        """Semantic key: the last-token hidden state of the base model, normalised."""
        ids = self.tok.apply_chat_template(
            chat_messages(self.anchor_system, {"role": "user", "content": text}),
            add_generation_prompt=True,
            return_tensors="pt",
        )
        ids = (ids["input_ids"] if hasattr(ids, "keys") else ids).to(self.model.device)
        if callable(getattr(self.model, "disable_adapter", None)):
            with self.model.disable_adapter():
                out = self.model(input_ids=ids, output_hidden_states=True)
            v = out.hidden_states[-1][0, -1].float()
            return v / v.norm()
        full = self.deltas
        try:
            self.deltas = {}
            self.materialize()
            out = self.model(input_ids=ids, output_hidden_states=True)
            v = out.hidden_states[-1][0, -1].float()
            return v / v.norm()
        finally:
            self.deltas = full
            self.materialize()

    def add(
        self, fid: str, pairs, key: str | None = None, note: str | None = None
    ) -> float:
        t = time.time()
        self.deltas[fid] = self._train_delta(pairs)
        self.keys[fid] = key or pairs[0][0]
        if note is not None:
            self.notes[fid] = note
        self.key_vecs[fid] = self.embed(self.keys[fid])
        self.materialize()
        return time.time() - t

    def revoke(self, fid: str) -> float:
        t = time.time()
        del self.deltas[fid]
        self.keys.pop(fid, None)
        self.notes.pop(fid, None)
        self.key_vecs.pop(fid, None)
        self.materialize()
        return time.time() - t

    def _cached_base_logits(self, prompts) -> list[torch.Tensor]:
        """Compute and cache frozen base logits for canary sets across rungs/writes."""
        cache = getattr(self, "_canary_base_cache", None)
        if cache is None:
            cache = {}
            self._canary_base_cache = cache
        key = (self.anchor_system, tuple(prompts))
        if key not in cache:
            full = self.deltas
            try:
                self.deltas = {}
                self.materialize()
                with torch.no_grad():
                    cache[key] = [
                        t.detach().cpu()
                        for t in self._logits_batch(self.model, prompts)
                    ]
            finally:
                self.deltas = full
                self.materialize()
        return cache[key]

    def _expert_kld(self, delta: dict, prompts=None) -> float:
        """Canary KLD of a single candidate expert vs the zeroed base."""
        prompts = list(self.kl_prompts if prompts is None else prompts)
        b = self._cached_base_logits(prompts)
        full = self.deltas
        try:
            with torch.no_grad():
                self.deltas = {"__tmp__": delta}
                self.materialize()
                a = self._logits_batch(self.model, prompts)
        finally:
            self.deltas = full
            self.materialize()
        ks = [sym_kl(x.to(y.device), y) for x, y in zip(b, a)]
        return sum(ks) / len(ks)

    def propose_and_commit(
        self,
        fid: str,
        pairs,
        key: str | None = None,
        kld_limit: float = 2.0,
        note: str | None = None,
    ) -> dict:
        """G1: train a candidate, commit only if its canary footprint is within limit.

        Atomic on failure: the delta is local until the commit block; the key is
        resolved before anything is written, and a commit is all-or-nothing.
        """
        key = key or pairs[0][0]
        delta = self._train_delta(pairs)
        kld = self._expert_kld(delta)
        if not kld <= kld_limit:  # a NaN divergence is rejected, not committed
            return {"committed": False, "kld": kld}
        self.deltas[fid] = delta
        self.keys[fid] = key
        if note is not None:
            self.notes[fid] = note
        self.key_vecs[fid] = self.embed(key)
        self.materialize()
        return {"committed": True, "kld": kld}

    def answer_routed(self, user: str, system: str | None = None) -> str:
        """Route to ONE expert (semantic keys, cosine), never the merged sum."""
        ids = sorted(self.deltas)
        if not ids:
            return self.answer(user, system)
        qv = self.embed(user)
        scores = torch.tensor([float(qv @ self.key_vecs[i]) for i in ids])
        if float(scores.max()) < self.tau:  # abstain: no expert, base answer only
            if callable(getattr(self.model, "disable_adapter", None)):
                with self.model.disable_adapter():
                    return self.answer(user, system)
            full = self.deltas
            try:
                self.deltas = {}
                self.materialize()
                return self.answer(user, system)
            finally:
                self.deltas = full
                self.materialize()
        chosen = ids[int(scores.argmax())]
        full = self.deltas
        try:
            chosen_delta = (
                full.get_narrow(chosen) if hasattr(full, "get_narrow") else full[chosen]
            )
            self.deltas = {chosen: chosen_delta}
            self.materialize()
            return self.answer(user, system)
        finally:
            self.deltas = full
            self.materialize()

    # -- behaviour --------------------------------------------------------
    def answer(
        self, user: str, system: str | None = None, max_new_tokens: int = 64
    ) -> str:
        return chat(
            self.tok,
            self.model,
            chat_messages(
                self.system if system is None else system,
                {"role": "user", "content": user},
            ),
            max_new_tokens=max_new_tokens,
        )

    def answer_batch(
        self,
        users: list[str],
        system: str | None = None,
        max_new_tokens: int = 64,
        batch_size: int = 32,
    ) -> list[str]:
        sys_msg = self.system if system is None else system
        msgs = [chat_messages(sys_msg, {"role": "user", "content": u}) for u in users]
        return chat_batch(
            self.tok,
            self.model,
            msgs,
            max_new_tokens=max_new_tokens,
            batch_size=batch_size,
        )


def _framed(s: str) -> bytes:
    b = s.encode()
    return b"%d:%b" % (len(b), b)


def _hash_text(h, s: str) -> None:
    h.update(_framed(s))


def _delta_digest(delta: dict) -> str:
    """Digest of an fp32 delta, as format-1 state hashes computed it."""
    h = hashlib.sha256()
    for n in sorted(delta):
        _hash_text(h, n)
        for t in (delta[n]["A"], delta[n]["B"]):
            h.update(t.float().contiguous().numpy().tobytes())
    return h.hexdigest()


def packed_digest(packed: dict) -> str:
    """Digest of a stored adapter record: the same record gives the same digest."""
    h = hashlib.sha256()
    _hash_text(h, packed["format"])
    for n in sorted(packed["tensors"]):
        _hash_text(h, n)
        for k in sorted(packed["tensors"][n]):
            t = packed["tensors"][n][k].contiguous()
            _hash_text(h, f"{k}|{t.dtype}|{tuple(t.shape)}")
            h.update(t.numpy().tobytes())
    return h.hexdigest()


def _blob(packed: dict | None) -> dict | None:
    return None if packed is None else record_to_blob(packed)


def _record(stored: dict | None) -> dict | None:
    return None if stored is None else blob_to_record(stored)


# built once: json.dumps with these options builds an encoder on every call
_canon = json.JSONEncoder(sort_keys=True, ensure_ascii=False, default=str).encode


def _digest_texts(texts) -> str:
    h = hashlib.sha256()
    for t in texts:
        _hash_text(h, t)
    return h.hexdigest()


def _shortlist_scorer_id(scorer) -> str:
    """Deterministic identifier for an optional Stage-1 hub shortlist scorer."""
    if scorer is None:
        return "none"
    cfg_fn = getattr(scorer, "config_id", None)
    if callable(cfg_fn):
        return str(cfg_fn())
    cls = f"{type(scorer).__module__}.{type(scorer).__qualname__}"
    if hasattr(scorer, "en_scorer") and hasattr(scorer, "tr_scorer"):
        return _canon(
            {
                "cls": cls,
                "force_lang": getattr(scorer, "force_lang", None),
                "en": _shortlist_scorer_id(scorer.en_scorer),
                "tr": _shortlist_scorer_id(scorer.tr_scorer),
            }
        )
    model = getattr(scorer, "model", None)
    cfg = getattr(model, "config", None)
    if cfg is None:
        cfg = getattr(getattr(model, "model", None), "config", None)
    if cfg is None and hasattr(model, "__getitem__"):
        try:
            cfg = getattr(getattr(model[0], "auto_model", None), "config", None)
        except Exception:
            cfg = None
    return _canon(
        {
            "cls": cls,
            "model_id": getattr(scorer, "model_id", None)
            or getattr(cfg, "_name_or_path", None),
            "revision": getattr(scorer, "revision", None)
            or getattr(cfg, "_commit_hash", None),
            "prefix": getattr(scorer, "prefix", None),
        }
    )


def _legacy_state_hash(
    base_hash, router_config, limits, relation_tau, entries, phrasings, digests
) -> str:
    """The state hash of format-1 files, exactly as the ledger computed it before v2."""
    h = hashlib.sha256()
    limits = [*limits, *(f"{r}={t}" for r, t in sorted(relation_tau.items()))]
    for s in (base_hash, router_config, *map(str, limits)):
        _hash_text(h, s)
    for fid in sorted(entries):
        entry = entries[fid]
        fields = [fid, entry["subject"], entry["answer"], entry["teach"]]
        fields.append(entry.get("relation", ""))
        names = sorted(entry.get("aliases", ()))
        for s in [*fields, entry["probe"], *sorted(phrasings[fid]), *names]:
            _hash_text(h, s)
        _hash_text(h, digests.get(fid, ""))
    return h.hexdigest()


class Ledger:
    """The entries of a store, with one active entry per (subject, relation) slot.

    With `adapter_mode="hypernetwork"` and `parts` (relic.hypernetwork.Parts) a write reads
    the fact's `teach` text once and gets its part and the part's key. The part is stored if,
    with every other part on, the model says the answer and the held-out prompts stay as
    they were; otherwise the part is trained as in "vnext_klod" and gets the same key. All
    parts are in the model at once and the keys choose, so no router runs for a query.

    A write whose subject is stored and whose relation the scorer cannot tell apart from
    a stored relation of that subject is not a new entry. With the same answer it adds its
    phrasing to the entry, with another answer it replaces the entry and keeps its
    phrasings (prereg SS96, SS104).

    Every write is kept: `writes[fid]` lists the writes an entry holds, its own first, and
    `history[fid]` the entries it superseded, oldest first. `revoke(fid)` removes a fact
    however many times it was written and brings back the entry it superseded, so removing
    an update restores the store as it was before the update. `retract(write_id)` removes
    one write and leaves the store as if that write had never happened.
    `keep_history=False` restores the behavior of the records up to entry 159: an update
    drops the entry it replaces, and a removal brings nothing back.

    Slot decision and store change happen under one lock, so commits from several threads
    have a serial order and each one decides against the state left by the one before.
    Serving swaps the active adapter in place and holds the same lock. This covers
    threads of one process; several processes on one file are not coordinated.
    """

    def __init__(
        self,
        store,
        scorer=None,
        tau: float = 0.7501,
        slot_theta: float = 0.8985,
        duplicate_theta: float | None = None,
        relation_tau: dict | None = None,
        kappa: float | None = None,
        keep_history: bool = True,
        router_mode: str = "legacy",
        verifier=None,
        shortlist_k: int = 8,
        morphology: bool = True,
        use_rewrites_in_verifier: bool = False,
        shortlist_scorer=None,
        store_independent_coref: bool = False,
        batched_train: bool = False,
        adapter_mode: str = DEFAULT_ADAPTER_MODE,
        klod_alpha: float = 0.99,
        klod_target_loss: str = "hinge_first_ce_tail",
        write_self_check: bool = True,
        parts=None,
    ):
        if router_mode not in ("legacy", "vnext"):
            raise ValueError(
                f"router_mode must be 'legacy' or 'vnext', got {router_mode!r}"
            )
        if adapter_mode not in ("legacy", "vnext_klod", "vnext_ntkl", "hypernetwork"):
            raise ValueError(
                "adapter_mode must be 'legacy', 'vnext_klod', 'vnext_ntkl' or "
                f"'hypernetwork', got {adapter_mode!r}"
            )
        if (adapter_mode == "hypernetwork") != (parts is not None):
            raise ValueError("`parts` and adapter_mode='hypernetwork' go together")
        if parts is not None:
            if router_mode != "legacy":
                raise ValueError("adapter_mode='hypernetwork' routes by its keys")
            if store.system != parts.system:
                raise ValueError(f"the network was trained under {parts.system!r}")
        if (
            adapter_mode == "legacy"
            and getattr(store, "model", None) is not None
            and getattr(store, "anchor_system", LEGACY_PROMPTS["anchor_system"])
            != LEGACY_PROMPTS["anchor_system"]
        ):
            warnings.warn(
                "Ledger(adapter_mode='legacy') with unified prompts is uncalibrated "
                "(E160: benign D_med=1.30, kappa=0.968 accepts 42/50 harmful adapters). "
                "Call use_prompts(store, LEGACY_PROMPTS) to reproduce E146, or use "
                "adapter_mode='vnext_klod'/'vnext_ntkl' with a calibrated kappa.",
                UserWarning,
                stacklevel=2,
            )
        if router_mode == "vnext" and verifier is None:
            raise ValueError("verifier is required when router_mode='vnext'")
        if (
            router_mode == "vnext"
            and use_rewrites_in_verifier
            and getattr(verifier, "use_rewrites", True) is False
        ):
            raise ValueError(
                "use_rewrites_in_verifier=True conflicts with verifier.use_rewrites=False"
            )
        self.store, self.scorer, self.parts = store, scorer, parts
        self.router_mode = router_mode
        self.verifier = verifier
        self.shortlist_k = shortlist_k
        self.morphology = morphology
        self.use_rewrites_in_verifier = use_rewrites_in_verifier
        self.shortlist_scorer = shortlist_scorer
        self.store_independent_coref = store_independent_coref
        self.batched_train = batched_train
        self.adapter_mode = adapter_mode
        self.klod_alpha = float(klod_alpha)
        self.klod_target_loss = (
            "ce" if adapter_mode == "vnext_ntkl" else str(klod_target_loss)
        )
        self.write_self_check = bool(write_self_check)
        self._vnext_router: TwoStageRouter | None = None
        self._subject_index: SubjectIndex | None = None
        self.tau, self.slot_theta = tau, slot_theta
        self.relation_tau = dict(relation_tau or {})
        # SS104: a same-answer write merges wherever a query would be routed to the entry
        self.duplicate_theta = tau if duplicate_theta is None else duplicate_theta
        if kappa is None:
            self.kappa = KAPPA if adapter_mode == "legacy" else KAPPA_VNEXT
        else:
            self.kappa = float(kappa)
        self.keep_history = keep_history
        self.entries: dict[str, dict] = {}
        self.phrasings: dict[str, list[str]] = {}
        # {entry: {phrasing: the write id that introduced it, or the entry it came from}}
        self.owners: dict[str, dict[str, str]] = {}
        self.writes: dict[str, list[dict]] = {}
        self.history: dict[str, list[dict]] = {}
        self.rewrites: dict[str, list[str]] = {}
        self.packed: dict[str, dict] = {}
        self._delta_digest: dict[str, str] = {}
        if isinstance(getattr(store, "deltas", None), dict) and not store.deltas:
            store.deltas = _PackedDeltaMap(self.packed)
        self.log: list[dict] = []
        self.lock = threading.RLock()
        self._router = None
        if router_mode == "vnext":
            self._subject_index = SubjectIndex(morphology=morphology)
            self._vnext_router = TwoStageRouter(
                self._subject_index,
                verifier,
                self._tau,
                relation_tau=self._relation_tau,
                shortlist_scorer=shortlist_scorer,
                shortlist_k=shortlist_k,
                use_rewrites=use_rewrites_in_verifier,
            )
            self._vnext_router.relation_tau = self._relation_tau

    @property
    def tau(self) -> float:
        return self._tau

    @tau.setter
    def tau(self, value: float) -> None:
        self._tau = value
        if self._vnext_router is not None:
            self._vnext_router.tau = value

    @property
    def relation_tau(self) -> dict:
        return self._relation_tau

    @relation_tau.setter
    def relation_tau(self, value: dict | None) -> None:
        self._relation_tau = dict(value or {})
        if self._vnext_router is not None:
            self._vnext_router.relation_tau = self._relation_tau

    # -- slots ------------------------------------------------------------
    def slot(self, fact: dict) -> str | None:
        """The entry that holds this fact's subject and relation, or None.

        A same-answer write needs `duplicate_theta`: merging it loses nothing stored. A
        different answer needs `slot_theta`, because replacing an entry drops a fact.
        """
        if self.router_mode == "vnext":
            assert self._subject_index is not None and self._vnext_router is not None
            self._vnext_router.use_rewrites = self.use_rewrites_in_verifier
            best, best_score = None, float("-inf")
            for fid in self._subject_index.entries_for_exact_subject(fact["subject"]):
                score = self._vnext_router.score_entry(fact["probe"], fid)
                limit = (
                    self.duplicate_theta
                    if self._same_answer(fid, fact)
                    else self.slot_theta
                )
                if score >= limit and score > best_score:
                    best, best_score = fid, score
            return best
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
        norm = normalize_v2 if self.router_mode == "vnext" else normalize
        return norm(stored).strip() == norm(fact["answer"]).strip()

    # -- bookkeeping ------------------------------------------------------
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
    def _check_finite(delta: dict) -> None:
        tensors = delta["tensors"].values() if "format" in delta else delta.values()
        for ts in tensors:
            for t in ts.values():
                if t.is_floating_point() and not bool(torch.isfinite(t).all()):
                    raise ValueError("non-finite adapter: refused")

    def _set_delta(self, fid: str, packed: dict) -> None:
        """Keep the stored record and make it available through `store.deltas`."""
        self.packed[fid] = packed
        self._delta_digest[fid] = packed_digest(packed)
        if isinstance(self.store.deltas, _PackedDeltaMap):
            self.store.deltas.clear_cache(fid)
            self.store.deltas._overrides.pop(fid, None)
        else:
            self.store.deltas[fid] = pad(unpack_delta(packed))

    def _snapshot(self, fid: str) -> dict:
        snap = {
            "entry": self.entries[fid],
            "phrasings": list(self.phrasings[fid]),
            "owners": dict(self.owners.get(fid, {})),
            "writes": [dict(w) for w in self.writes.get(fid, [])],
            "packed": self.packed.get(fid),
            "digest": self._delta_digest.get(fid),
        }
        if self.router_mode == "vnext":
            snap["rewrites"] = list(self.rewrites.get(fid, []))
        return snap

    def _forget(self) -> None:
        """Purge what a removed entry leaves outside the ledger: caches, loaded weights."""
        for obj in (self.verifier, self.shortlist_scorer, self.scorer):
            fn = getattr(obj, "clear_cache", None)
            if callable(fn):
                fn()
            elif hasattr(obj, "_cache") and isinstance(obj._cache, dict):
                obj._cache.clear()
        if isinstance(self.store.deltas, _PackedDeltaMap):
            self.store.deltas.clear_cache()
        if self.parts is not None:
            self.parts.sync(self.packed, self._delta_digest)
        if not getattr(self.store, "_is_zeroed", True):  # a part is in the model
            self.store.materialize()

    def _remove_active(self, fid: str) -> None:
        del self.entries[fid], self.phrasings[fid]
        self.owners.pop(fid, None)
        self.writes.pop(fid, None)
        self.rewrites.pop(fid, None)
        self.packed.pop(fid, None)
        self._delta_digest.pop(fid, None)
        if isinstance(self.store.deltas, _PackedDeltaMap):
            self.store.deltas.clear_cache(fid)
            self.store.deltas._overrides.pop(fid, None)
        else:
            self.store.deltas.pop(fid, None)
        self.store.keys.pop(fid, None)
        if self.router_mode == "vnext":
            assert self._vnext_router is not None
            self._vnext_router.remove(fid)
        else:
            self._router = None

    def _activate(self, snap: dict) -> str:
        entry = snap["entry"]
        fid = entry["id"]
        self.entries[fid] = entry
        self.phrasings[fid] = list(snap["phrasings"])
        self.owners[fid] = dict(snap["owners"])
        self.writes[fid] = [dict(w) for w in snap["writes"]]
        self.store.keys[fid] = entry["probe"]
        if snap["packed"] is not None:
            self._set_delta(fid, snap["packed"])
        if self.router_mode == "vnext":
            assert self._vnext_router is not None
            rws = list(snap.get("rewrites", []))
            self.rewrites[fid] = rws
            self._vnext_router.add(
                fid, entry, phrasings=self.phrasings[fid], rewrites=rws
            )
        else:
            self._router = None
        return fid

    @staticmethod
    def _drop_owned_in_record(
        phrasings: list[str],
        owners: dict[str, str],
        writes: list[dict],
        removed: set[str],
    ) -> bool:
        changed = False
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
                changed = True
        return changed

    def _drop_owned(self, removed: set[str]) -> None:
        """Remove the phrasings that the removed writes introduced, wherever they live.

        A phrasing that another remaining write of the same record also gives passes to
        that write, as it would have been added by it had the removed write never happened.
        """
        for fid in self.entries:
            owners = self.owners.setdefault(fid, {})
            changed = self._drop_owned_in_record(
                self.phrasings[fid], owners, self.writes.get(fid, []), removed
            )
            if changed and self.router_mode == "vnext":
                assert self._vnext_router is not None
                self._vnext_router.update_phrasings(fid, self.phrasings[fid])
        for stack in self.history.values():
            for snap in stack:
                self._drop_owned_in_record(
                    snap["phrasings"], snap["owners"], snap["writes"], removed
                )

    def _resync_subject_index(self) -> None:
        """Resync the persistent SubjectIndex in place from active entries."""
        if self._subject_index is None:
            return
        for fid in list(self._subject_index._entries):
            self._subject_index.remove(fid)
        for fid in sorted(self.entries):
            self._subject_index.add(
                fid,
                self.entries[fid],
                phrasings=self.phrasings[fid],
                rewrites=self.rewrites.get(fid, []),
            )

    def _checkpoint(self) -> dict:
        """Everything a transaction can change, to put back if it fails halfway."""
        cp = {
            "entries": dict(self.entries),
            "phrasings": {k: list(v) for k, v in self.phrasings.items()},
            "owners": {k: dict(v) for k, v in self.owners.items()},
            "writes": {k: [dict(w) for w in v] for k, v in self.writes.items()},
            "history": {
                k: [
                    {
                        **s,
                        "phrasings": list(s["phrasings"]),
                        "owners": dict(s["owners"]),
                        "writes": [dict(w) for w in s["writes"]],
                        **(
                            {"rewrites": list(s["rewrites"])} if "rewrites" in s else {}
                        ),
                    }
                    for s in v
                ]
                for k, v in self.history.items()
            },
            "packed": dict(self.packed),
            "digests": dict(self._delta_digest),
            "deltas": (
                None
                if isinstance(self.store.deltas, _PackedDeltaMap)
                else dict(self.store.deltas)
            ),
            "delta_overrides": (
                dict(self.store.deltas._overrides)
                if isinstance(self.store.deltas, _PackedDeltaMap)
                else None
            ),
            "keys": dict(self.store.keys),
            "log": len(self.log),
        }
        if self.router_mode == "vnext":
            cp["rewrites"] = {k: list(v) for k, v in self.rewrites.items()}
        return cp

    def _restore(self, cp: dict) -> None:
        self.entries, self.phrasings = cp["entries"], cp["phrasings"]
        self.owners, self.writes, self.history = (
            cp["owners"],
            cp["writes"],
            cp["history"],
        )
        self.packed, self._delta_digest = cp["packed"], cp["digests"]
        if cp["deltas"] is None:
            if isinstance(self.store.deltas, _PackedDeltaMap):
                self.store.deltas.rebind(self.packed)
            else:
                self.store.deltas = _PackedDeltaMap(self.packed)
            if cp["delta_overrides"]:
                self.store.deltas._overrides.update(cp["delta_overrides"])
        else:
            self.store.deltas.clear()
            self.store.deltas.update(cp["deltas"])
        self.store.keys.clear()
        self.store.keys.update(cp["keys"])
        del self.log[cp["log"] :]
        if self.router_mode == "vnext":
            self.rewrites = cp["rewrites"]
            self._resync_subject_index()
        else:
            self._router = None
        self._forget()

    def _rebuild_router(self) -> None:
        if self.router_mode == "vnext" or self.parts is not None:
            return
        self._router = None
        _ = self.router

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

    # -- transactions -----------------------------------------------------
    def commit(
        self,
        fact: dict,
        delta: dict | None = None,
        rewrites: list[str] | None = None,
        **extra,
    ) -> dict:
        """Apply one write atomically: insert, duplicate (new phrasing) or update.

        `delta` is an adapter ({module: {"A", "B"}}) or a stored record (pack_delta);
        an adapter with a non-finite value is refused. `extra` goes into the log record.
        """
        with self.lock:
            self._check_fact(fact)
            fid = fact["id"]
            self._check_new_id(fid)
            if delta is not None:
                self._check_finite(delta)
                if "format" not in delta:
                    delta = pack_delta(trim_rank(delta))
                if self.parts is not None and KEYED not in delta["tensors"]:
                    raise ValueError("the part has no key, so nothing would open it")
            old = self.slot(fact)
            if old is not None and self._same_answer(old, fact):
                added = fact["probe"] != self.entries[old]["probe"] and (
                    fact["probe"] not in self.phrasings[old]
                )
                if added:
                    self.phrasings[old].append(fact["probe"])
                    self.owners.setdefault(old, {})[fact["probe"]] = fid
                    if self.router_mode == "vnext":
                        assert self._vnext_router is not None
                        self._vnext_router.update_phrasings(old, self.phrasings[old])
                self.writes[old].append({"fact": fact, "added_phrasing": added})
                if self.router_mode == "legacy":
                    self._router = None
                return self._record("duplicate", old, written=fid, **extra)
            kept, stack = [], []
            if old is not None:
                # the replaced entry's prompts stay as phrasings, each with its owner
                inherited = self.owners.get(old, {})
                kept = [(self.entries[old]["probe"], old)]
                kept += [(p, inherited.get(p, old)) for p in self.phrasings[old]]
                if self.keep_history:
                    stack = self.history.pop(old, []) + [self._snapshot(old)]
                self._remove_active(old)
            kept = [(p, o) for p, o in kept if p != fact["probe"]]
            self.entries[fid] = fact
            self.phrasings[fid] = [p for p, _ in kept]
            self.owners[fid] = dict(kept)
            self.writes[fid] = [{"fact": fact, "added_phrasing": False}]
            if stack:
                self.history[fid] = stack
            self.store.keys[fid] = fact["probe"]
            if delta is not None:
                self._set_delta(fid, delta)
            if self.router_mode == "vnext":
                assert self._vnext_router is not None
                rws = list(rewrites) if rewrites else []
                self.rewrites[fid] = rws
                self._vnext_router.add(
                    fid, fact, phrasings=self.phrasings[fid], rewrites=rws
                )
            else:
                self._router = None
            if old is None:
                return self._record("insert", fid, **extra)
            return self._record("update", fid, superseded=old, **extra)

    def _revoke_active(self, fid: str) -> str | None:
        """Remove an active entry; the entry it superseded, if any, becomes active again."""
        stack = self.history.pop(fid, [])
        self._remove_active(fid)
        if not (stack and self.keep_history):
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
                self._rebuild_router()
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
            self._rebuild_router()
            seconds = round(time.perf_counter() - t0, 6)
            return self._record(
                "revoke", fid, purged_from=found[0], restored=None, seconds=seconds
            )

    def _can_train(self) -> bool:
        return getattr(self.store, "model", None) is not None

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
            self._rebuild_router()
            extra["seconds"] = round(time.perf_counter() - t0, 6)
            return self._record("retract", owner, write=write_id, **extra)

    def _replay(self, facts: list[dict], cause: str) -> tuple[str | None, list[str]]:
        """Write the facts again in order: (the write stored as an entry, rejected)."""
        stored, rejected = None, []
        for f in facts:
            if self._can_train():
                event = self.write(f, cause=cause)
            else:
                event = self.commit(f, cause=cause)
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
        # the superseded entry is rebuilt from its next write; its adapter is retrained
        # when the ledger has a model, and dropped otherwise
        rejected = []
        for k, w in enumerate(ws[1:], 1):
            ladder_out = (
                self._ladder(w["fact"], instead_of=owner) if self._can_train() else None
            )
            packed = None if ladder_out is None else ladder_out["packed"]
            if self._can_train() and packed is None:
                rejected.append(w["fact"]["id"])
                continue
            heir = w["fact"]
            snap["entry"] = heir
            snap["writes"] = [{"fact": heir, "added_phrasing": False}] + [
                x for x in ws[k + 1 :]
            ]
            snap["packed"] = packed
            snap["digest"] = None if packed is None else packed_digest(packed)
            if self.router_mode == "vnext":
                snap["rewrites"] = (
                    list(ladder_out["rewrites"])
                    if (ladder_out is not None and ladder_out.get("rewrites_used"))
                    else []
                )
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

    def _rewrites(self, fact: dict) -> list[str]:
        """Phrasings by the base model, from the subject and the edit prompt alone."""
        store = self.store
        prompt = REWRITE_USER.format(subject=fact["subject"], probe=fact["probe"])
        messages = [
            {"role": "system", "content": REWRITE_SYSTEM},
            {"role": "user", "content": prompt},
        ]
        model = getattr(store, "model", None)
        if callable(getattr(model, "disable_adapter", None)):
            with model.disable_adapter():
                text = chat(store.tok, model, messages, max_new_tokens=96)
            return parse_rewrites(text, fact["probe"], fact["subject"])
        full = store.deltas
        try:
            store.deltas = {}
            store.materialize()
            text = chat(store.tok, store.model, messages, max_new_tokens=96)
        finally:
            store.deltas = full
            store.materialize()
        return parse_rewrites(text, fact["probe"], fact["subject"])

    def _ladder(self, fact: dict, instead_of: str | None = None) -> dict:
        """The fact's part: written by the network if there is one and the part holds, else
        trained. `instead_of`: the active entry that is off while the part is checked.
        """
        if self.parts is None:
            return self._train_rungs(fact)
        out = self._written(fact, instead_of)
        if out["packed"] is not None or "key" in out["rejected_rungs"]:
            return out
        trained = self._train_rungs(fact)
        for k in ("tried", "rejected_rungs"):
            trained[k] = {**out[k], **trained[k]}
        if trained["packed"] is not None:
            trained["packed"] = with_key(trained["packed"], *key_of(out["record"]))
        return trained

    def _written(self, fact: dict, instead_of: str | None) -> dict:
        """Rung H: one pass of the network, checked the way the part will be served."""
        store, record = self.store, self.parts.write(fact["teach"])
        out = {"packed": None, "tried": {}, "rejected_rungs": {}, "record": record}
        own, *others = (
            store._encode_anchor(q)[None] for q in (fact["probe"], *HELDOUT_CANARIES)
        )
        if not self.parts.opens(record, [own])[0]:  # training cannot mend the key
            out["rejected_rungs"]["key"] = (
                "the key stays shut for the fact's own prompt"
            )
            return out
        fid, digest = fact["id"], packed_digest(record)
        kld = 0.0  # a prompt that opens nothing runs through the unmodified model
        if any(self.parts.opens(record, others, keep=True)):
            base = store._cached_base_logits(HELDOUT_CANARIES)
            with torch.no_grad(), self.parts.on({fid: record}, {fid: digest}):
                now = store._logits_batch(store.model, HELDOUT_CANARIES)
            kld = float(np.mean([sym_kl(b, a.cpu()) for b, a in zip(base, now)]))
        out["tried"]["H"] = kld
        if not kld <= self.kappa:
            out["rejected_rungs"]["H"] = "divergence"
            return out
        if self.write_self_check:
            digests = {k: v for k, v in self._delta_digest.items() if k != instead_of}
            digests[fid] = digest
            with self.parts.on(ChainMap({fid: record}, self.packed), digests):
                said = store.answer(fact["probe"], max_new_tokens=32)
            if not word_hit(said, fact["answer"]):
                out["rejected_rungs"]["H"] = "the model does not say the answer"
                return out
        out.update(
            packed=record,
            rung="H",
            kld=kld,
            seed=None,
            rewrites=[],
            rewrites_used=False,
        )
        return out

    def _train_rungs(self, fact: dict) -> dict:
        """Train the rungs in order; the first finite adapter with D <= kappa is kept.

        An adapter with a non-finite value is rejected before its divergence is read.
        """
        short = fact_pairs(fact)
        generated = self._rewrites(fact)
        full = short + [(r, fact["answer"]) for r in generated]
        store, weight = self.store, self.store.kl_lambda
        out = {
            "packed": None,
            "tried": {},
            "rejected_rungs": {},
            "rewrites": generated,
            "rewrites_used": False,
        }
        try:
            for name, seed, kl_lambda, rewrites in LADDER:
                store.kl_lambda = kl_lambda
                try:
                    if self.adapter_mode != "legacy":
                        from relic.adapter_vnext import (
                            depth_down_proj_spec,
                            train_adapter_vnext,
                        )

                        spec = depth_down_proj_spec(store.model, r=2)
                        packed = train_adapter_vnext(
                            store,
                            spec,
                            full if rewrites else short,
                            seed=seed,
                            loss_mode="klod",
                            alpha=self.klod_alpha,
                            target_loss=self.klod_target_loss,
                        )
                    elif self.batched_train:
                        packed = train_adapter_packed(
                            store, full if rewrites else short, seed, batched=True
                        )
                    else:
                        packed = train_adapter_packed(
                            store, full if rewrites else short, seed
                        )
                    self._check_finite(packed)
                except NonFiniteAdapter:
                    out["rejected_rungs"][name] = "non-finite adapter"
                    continue
                except ValueError as e:
                    if "non-finite" not in str(e):
                        raise
                    out["rejected_rungs"][name] = "non-finite adapter"
                    continue
                eval_delta = (
                    unpack_delta(packed)
                    if self.adapter_mode != "legacy"
                    else pad(unpack_delta(packed))
                )
                kld = store._expert_kld(eval_delta, HELDOUT_CANARIES)
                out["tried"][name] = kld
                if kld <= self.kappa:  # a NaN divergence is rejected, not committed
                    if (
                        self.write_self_check
                        and name == "A1"
                        and self.adapter_mode != "legacy"
                    ):
                        saved_deltas = store.deltas
                        try:
                            store.deltas = {"__check__": eval_delta}
                            store.materialize()
                            probe_ans = store.answer(fact["probe"], max_new_tokens=32)
                        finally:
                            store.deltas = saved_deltas
                            store.materialize()
                        if not word_hit(probe_ans, fact["answer"]):
                            orig_steps = store.steps
                            try:
                                store.steps = max(orig_steps, 28)
                                packed_s28 = train_adapter_vnext(
                                    store,
                                    spec,
                                    full if rewrites else short,
                                    seed=seed,
                                    loss_mode="klod",
                                    alpha=self.klod_alpha,
                                    target_loss=self.klod_target_loss,
                                )
                                self._check_finite(packed_s28)
                                eval_s28 = unpack_delta(packed_s28)
                                kld_s28 = store._expert_kld(eval_s28, HELDOUT_CANARIES)
                                out["tried"]["A1_S28"] = kld_s28
                                if kld_s28 <= self.kappa:
                                    out.update(
                                        packed=packed_s28,
                                        rung="A1_S28",
                                        kld=kld_s28,
                                        seed=seed,
                                        rewrites_used=rewrites,
                                    )
                                    return out
                            except (NonFiniteAdapter, ValueError):
                                out["rejected_rungs"]["A1_S28"] = "non-finite adapter"
                            finally:
                                store.steps = orig_steps
                    out.update(
                        packed=packed,
                        rung=name,
                        kld=kld,
                        seed=seed,
                        rewrites_used=rewrites,
                    )
                    return out
        finally:
            store.kl_lambda = weight
        return out

    def write(self, fact: dict, **extra) -> dict:
        """Train the fact's adapter: the first rung of the ladder under `self.kappa`.

        The store's one model is parked while a candidate trains, so a write holds the
        lock throughout. If no rung passes, the write commits nothing and the log records
        the rejection, with the reason of each rung. `extra` goes into the log record.
        """
        with self.lock:
            t0 = time.perf_counter()
            self._check_fact(fact, "teach")
            self._check_new_id(fact["id"])
            old = self.slot(fact)
            if old is not None and self._same_answer(old, fact):
                seconds = round(time.perf_counter() - t0, 3)
                return self.commit(fact, seconds=seconds, **extra)
            out = self._ladder(fact, instead_of=old)
            seconds = round(time.perf_counter() - t0, 3)
            info = {"tried": out["tried"], "rejected_rungs": out["rejected_rungs"]}
            if out["packed"] is None:
                return self._record(
                    "reject", fact["id"], **info, seconds=seconds, **extra
                )
            rewrites = (
                out.get("rewrites")
                if (self.router_mode == "vnext" and out.get("rewrites_used"))
                else None
            )
            return self.commit(
                fact,
                out["packed"],
                rewrites=rewrites,
                rung=out["rung"],
                kld=out["kld"],
                seed=out["seed"],
                **info,
                seconds=seconds,
                **extra,
            )

    # -- reads ------------------------------------------------------------
    @property
    def router(self):
        if self.router_mode == "vnext":
            assert self._vnext_router is not None
            self._vnext_router.tau = self._tau
            self._vnext_router.relation_tau = self._relation_tau
            self._vnext_router.use_rewrites = self.use_rewrites_in_verifier
            return self._vnext_router
        if self._router is None:
            facts = [self.entries[fid] for fid in sorted(self.entries)]
            extra = {
                f"{f['subject']}\t{f['probe']}": self.phrasings[f["id"]] for f in facts
            }
            router = RouterV7(facts, self.scorer, self.tau, extra, self.relation_tau)
            self._router = (router, facts)
        return self._router

    def ask(self, query: str, history=()) -> dict:
        """The answer and the entry that produced it (None: the unmodified base model).

        `history` holds the earlier user turns; a pronoun in the query is resolved against
        them, and the model sees the resolved question.
        """
        with self.lock:
            if self.parts is not None:
                return self._ask_parts(resolve_reference_independent(query, history))
            if self.router_mode == "vnext":
                router = self.router
                query = (
                    resolve_reference_independent(query, history)
                    if self.store_independent_coref
                    else resolve_reference(query, history, router)
                )
                fid, score = router.route(query)
            else:
                router, facts = self.router
                query = (
                    resolve_reference_independent(query, history)
                    if self.store_independent_coref
                    else resolve_reference(query, history, router)
                )
                j, score = router.route(query)
                fid = None if j is None else facts[j]["id"]
            if fid not in self.store.deltas:  # an entry acts only through its adapter
                return {
                    "answer": base_answer(self.store, query),
                    "entry": None,
                    "score": score,
                }
            answer = serve_expert(self.store, fid, query)
            return {"answer": answer, "entry": fid, "score": score}

    def _ask_parts(self, query: str) -> dict:
        """Every part is on and the keys choose. `entry` is the opened part with the highest
        score; `entries` are all that opened, and their updates add up."""
        with self.parts.on(self.packed, self._delta_digest) as parts:
            answer = self.store.answer(query)
            opened, scores = parts.opened[0], parts.scores
            fids = list(parts.fids)
        if scores is None:
            return {"answer": answer, "entry": None, "entries": [], "score": 0.0}
        by = dict(zip(fids, scores[0].tolist()))
        opened = sorted(opened, key=lambda f: (-by[f], f))
        return {
            "answer": answer,
            "entry": opened[0] if opened else None,
            "entries": opened,
            "score": max(by.values()),
        }

    def ask_multihop(self, hops: list[str], history=()) -> dict:
        """Staged multi-hop serving: routes one isolated adapter per hop without summing.

        Each hop template after the first may contain ``{prev}`` (substituted with the
        cleaned answer entity of the previous hop) or refer via pronouns resolved from
        the accumulated hop history. Preserves exact per-hop attribution and removal.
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

    def _config_v2(self) -> list[str]:
        """Everything outside the entries that decides how the legacy store behaves."""
        st = self.store
        parts = ["state-hash-v2", st.base_hash, str(getattr(st, "revision", None))]
        parts.append(st.router_config)
        parts += [repr(self.tau), repr(self.slot_theta), repr(self.duplicate_theta)]
        parts += [f"{r}={t!r}" for r, t in sorted(self.relation_tau.items())]
        parts += [f"kappa={self.kappa!r}", f"keep_history={self.keep_history}"]
        parts += [_canon(LADDER), _canon(R2), f"b_mult={B_MULT}"]
        parts += [f"steps={getattr(st, 'steps', None)!r}"]
        parts += [f"lr={getattr(st, 'lr', None)!r}"]
        parts += [f"{k}={getattr(st, k, None)!r}" for k in PROMPT_FIELDS]
        parts.append(_digest_texts(HELDOUT_CANARIES))
        parts.append(_digest_texts(getattr(st, "kl_prompts", CANARIES)))
        if self.store_independent_coref:
            parts.append("store_independent_coref=True")
        if self.batched_train:
            parts.append("batched_train=True")
        if self.adapter_mode != "legacy":
            parts.append(f"adapter_mode={self.adapter_mode}")
        if self.parts is not None:
            parts += [f"network={self.parts.sha256}", f"check={self.write_self_check}"]
            parts.append(f"klod={self.klod_alpha!r}|{self.klod_target_loss}")
        return parts

    def _config(self) -> list[str]:
        """Everything outside the entries that decides how the store behaves."""
        parts = self._config_v2()
        if self.router_mode != "vnext":
            return parts
        assert self.verifier is not None
        parts[0] = "state-hash-v3"
        parts += [
            f"router_mode={self.router_mode}",
            f"verifier={self.verifier.config_id()}",
            f"shortlist_k={self.shortlist_k!r}",
            f"morphology={self.morphology}",
            f"use_rewrites_in_verifier={self.use_rewrites_in_verifier}",
            f"shortlist_scorer={_shortlist_scorer_id(self.shortlist_scorer)}",
        ]
        return parts

    @staticmethod
    def _hash_record(
        h, fid, entry, phrasings, owners, writes, digest, rewrites=None
    ) -> None:
        text = _canon(entry)
        out = [fid, text, str(len(phrasings))]
        for p in sorted(phrasings):
            out += [p, str(owners.get(p))]
        out.append(str(len(writes)))
        for w in sorted(writes, key=lambda w: w["fact"]["id"]):
            same = w["fact"] is entry
            out += [text if same else _canon(w["fact"]), str(w["added_phrasing"])]
        out.append(digest or "")
        if rewrites is not None:
            out += [str(len(rewrites)), *sorted(rewrites)]
        h.update(b"".join(map(_framed, out)))

    def _compute_state_hash(
        self, config_parts: list[str], include_rewrites: bool
    ) -> str:
        h = hashlib.sha256()
        for s in config_parts:
            _hash_text(h, s)
        fids = (
            sorted(set(self.entries) | set(self.rewrites))
            if include_rewrites
            else sorted(self.entries)
        )
        for fid in fids:
            self._hash_record(
                h,
                fid,
                self.entries.get(fid, {}),
                self.phrasings.get(fid, []),
                self.owners.get(fid, {}),
                self.writes.get(fid, []),
                self._delta_digest.get(fid),
                rewrites=self.rewrites.get(fid, []) if include_rewrites else None,
            )
            stack = self.history.get(fid, [])
            _hash_text(h, f"history:{len(stack)}")
            for snap in stack:
                self._hash_record(
                    h,
                    snap["entry"]["id"],
                    snap["entry"],
                    snap["phrasings"],
                    snap["owners"],
                    snap["writes"],
                    snap["digest"],
                    rewrites=snap.get("rewrites", []) if include_rewrites else None,
                )
        return h.hexdigest()

    def _state_hash_v2(self) -> str:
        return self._compute_state_hash(self._config_v2(), include_rewrites=False)

    def state_hash(self) -> str:
        """A function of the state: the configuration, and each entry with its writes,
        phrasings, adapter record and the entries it superseded.

        A delta is hashed once when it is committed; hashing every tensor of a large
        store on each commit would make a commit linear in the size of the store.
        """
        return self._compute_state_hash(
            self._config(), include_rewrites=(self.router_mode == "vnext")
        )

    # -- durability -------------------------------------------------------
    def save(self, path) -> None:
        """Write the state to a new file and rename it: a crash leaves the old file whole.

        Adapters are written as their stored records (int8 rows, 373 KB for the adopted
        rank-2 adapter), not as the padded tensors that serving swaps in.
        """
        path = Path(path)
        tmp = path.with_name(f"{path.name}.tmp")
        with self.lock, _file_lock(path, exclusive=True):
            state = {
                "format": 3 if self.router_mode == "vnext" else 2,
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
                "router_config": self.store.router_config,
                "state_hash": self.state_hash(),
            }
            if self.router_mode == "vnext":
                state["rewrites"] = self.rewrites
            with tmp.open("wb") as f:
                torch.save(state, f)
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp, path)

    def config(self) -> dict:
        """The settings a ledger is built with, written into its file (Ledger.from_file)."""
        cfg = {
            "tau": self.tau,
            "slot_theta": self.slot_theta,
            "duplicate_theta": self.duplicate_theta,
            "relation_tau": dict(self.relation_tau),
            "kappa": self.kappa,
            "keep_history": self.keep_history,
            "prompts": {k: getattr(self.store, k, None) for k in PROMPT_FIELDS},
        }
        if self.router_mode == "vnext":
            cfg.update(
                {
                    "router_mode": self.router_mode,
                    "shortlist_k": self.shortlist_k,
                    "morphology": self.morphology,
                    "use_rewrites_in_verifier": self.use_rewrites_in_verifier,
                }
            )
        if self.store_independent_coref:
            cfg["store_independent_coref"] = True
        if self.batched_train:
            cfg["batched_train"] = True
        if self.adapter_mode != "legacy":
            cfg["adapter_mode"] = self.adapter_mode
            cfg["klod_alpha"] = self.klod_alpha
            if self.klod_target_loss != "hinge":
                cfg["klod_target_loss"] = self.klod_target_loss
            if self.write_self_check:
                cfg["write_self_check"] = True
        if self.parts is not None:
            cfg["network"] = self.parts.sha256
        return cfg

    @classmethod
    def default(
        cls,
        model_name: str = "Qwen/Qwen2.5-1.5B-Instruct",
        *,
        scorer_name: str = "lang_split",
        device: str = "cuda",
        kappa: float = KAPPA_VNEXT,
        network=None,
    ) -> Ledger:
        """Build the E172 default store and ledger (144 KB KLOD + lang_split + RELATION_TAU).

        `network`: the file of a trained hypernetwork; parts are then written in one pass.
        """
        from relic.router import RELATION_TAU, make_scorer

        store = DeltaStore(
            model_name, steps=16, capacity=1, adapter_mode=DEFAULT_ADAPTER_MODE
        )
        scorer = make_scorer(scorer_name, device=device)
        parts = None if network is None else Parts(store.model, store.tok, network)
        return cls(
            store,
            scorer,
            relation_tau=RELATION_TAU,
            kappa=kappa,
            adapter_mode=DEFAULT_ADAPTER_MODE if parts is None else "hypernetwork",
            parts=parts,
            klod_alpha=0.99,
            klod_target_loss="hinge_first_ce_tail",
            write_self_check=True,
        )

    @classmethod
    def from_file(
        cls,
        path,
        store,
        scorer=None,
        verifier=None,
        shortlist_scorer=None,
        *,
        parts=None,
        allow_unsafe_pickle: bool = False,
    ) -> Ledger:
        """The ledger a file was written by: its settings and prompts, then its state.

        Loads with ``weights_only=True`` by default so untrusted files cannot execute
        arbitrary code before ``state_hash()`` is verified.
        """
        p = Path(path)
        with _file_lock(p, exclusive=False):
            state = torch.load(
                p, map_location="cpu", weights_only=not allow_unsafe_pickle
            )
        if "config" not in state:
            raise ValueError(f"{path}: the file does not record its ledger settings")
        cfg = state["config"]
        wrote = cfg.get("network")
        if wrote != (None if parts is None else parts.sha256):
            raise ValueError(f"{path}: its parts were written by network {wrote}")
        use_prompts(store, cfg["prompts"])
        mode = cfg.get("router_mode", "legacy")
        if mode == "legacy" and state.get("format") == 3:
            mode = "vnext"
        ledger = cls(
            store,
            scorer,
            cfg["tau"],
            cfg["slot_theta"],
            cfg["duplicate_theta"],
            cfg["relation_tau"],
            kappa=cfg["kappa"],
            keep_history=cfg["keep_history"],
            router_mode=mode,
            verifier=verifier,
            shortlist_k=cfg.get("shortlist_k", 8),
            morphology=cfg.get("morphology", True),
            use_rewrites_in_verifier=cfg.get("use_rewrites_in_verifier", False),
            shortlist_scorer=shortlist_scorer,
            store_independent_coref=cfg.get("store_independent_coref", False),
            batched_train=cfg.get("batched_train", False),
            adapter_mode=cfg.get("adapter_mode", "legacy"),
            klod_alpha=cfg.get("klod_alpha", 0.99),
            klod_target_loss=cfg.get("klod_target_loss", "hinge"),
            write_self_check=cfg.get("write_self_check", False),
            parts=parts,
        )
        ledger.load(path, state)
        return ledger

    def _apply_loaded_state(self, state: dict, include_rewrites: bool) -> None:
        self.entries, self.phrasings = state["entries"], state["phrasings"]
        self.owners = state.get("owners") or {
            f: {p: f for p in ps} for f, ps in self.phrasings.items()
        }
        self.writes = state["writes"]
        if include_rewrites:
            raw_rewrites = state["rewrites"]
            self.rewrites = {fid: list(rws) for fid, rws in raw_rewrites.items()}
            for fid in self.entries:
                self.rewrites.setdefault(fid, [])
        elif self.router_mode == "vnext":
            self.rewrites = {fid: [] for fid in self.entries}
        else:
            self.rewrites = {}
        self.history = {
            fid: [
                {
                    "owners": {p: snap["entry"]["id"] for p in snap["phrasings"]},
                    **({"rewrites": []} if self.router_mode == "vnext" else {}),
                    **snap,
                    "packed": _record(snap["packed"]),
                }
                for snap in stack
            ]
            for fid, stack in state["history"].items()
        }
        self.log = state["log"]
        self.store.router_config = state["router_config"]
        self.store.keys = {f: e["probe"] for f, e in self.entries.items()}
        self.packed, self._delta_digest = {}, {}
        self.store.deltas = _PackedDeltaMap(self.packed)
        for fid, stored in state["packed"].items():
            self._set_delta(fid, _record(stored))
        for stack in self.history.values():
            for snap in stack:
                snap["digest"] = (
                    None if snap["packed"] is None else packed_digest(snap["packed"])
                )

    def _load_v2(self, path, state: dict) -> None:
        self._apply_loaded_state(state, include_rewrites=False)
        if self._state_hash_v2() != state["state_hash"]:
            raise ValueError(f"{path}: state hash does not match its contents")
        if self.router_mode == "vnext":
            self._resync_subject_index()
        else:
            self._router = None

    def load(
        self, path, state: dict | None = None, *, allow_unsafe_pickle: bool = False
    ) -> None:
        if state is None:
            state = torch.load(
                path, map_location="cpu", weights_only=not allow_unsafe_pickle
            )
        with self.lock:
            cp = self._checkpoint()
            old_log_ref = self.log
            old_log_items = list(self.log)
            old_router_config = self.store.router_config
            old_router = self._router
            try:
                if "format" not in state:
                    self._load_v1(path, state)
                else:
                    fmt = state["format"]
                    if fmt == 2:
                        self._load_v2(path, state)
                    elif fmt == 3:
                        if self.router_mode != "vnext":
                            raise ValueError(
                                f"{path}: format 3 requires router_mode='vnext'"
                            )
                        if "rewrites" not in state:
                            raise ValueError(
                                f"{path}: state hash does not match its contents"
                            )
                        self._apply_loaded_state(state, include_rewrites=True)
                        if self.state_hash() != state["state_hash"]:
                            raise ValueError(
                                f"{path}: state hash does not match its contents"
                            )
                        self._resync_subject_index()
                    else:
                        raise ValueError(f"{path}: unknown state format {fmt!r}")
                self._forget()
                if self._can_train() and callable(
                    getattr(self.store, "materialize", None)
                ):
                    self.store.materialize()
            except BaseException:
                old_log_ref[:] = old_log_items
                self.log = old_log_ref
                self._restore(cp)
                self.store.router_config = old_router_config
                self._router = old_router
                raise

    def _load_v1(self, path, state) -> None:
        """A file written before format 2: verify its own hash, then convert it.

        Format 1 kept no superseded entries, no duplicate writes and no owners of
        phrasings, so the converted ledger has an empty history, one write per entry, and
        each phrasing owned by its entry.
        """
        digests = {f: _delta_digest(d) for f, d in state["deltas"].items()}
        legacy = _legacy_state_hash(
            getattr(self.store, "legacy_base_hash", self.store.base_hash),
            state["router_config"],
            [self.tau, self.slot_theta, self.duplicate_theta],
            self.relation_tau,
            state["entries"],
            state["phrasings"],
            digests,
        )
        if legacy != state["state_hash"]:
            raise ValueError(f"{path}: state hash does not match its contents")
        self.entries, self.phrasings = state["entries"], state["phrasings"]
        self.owners = {f: {p: f for p in ps} for f, ps in self.phrasings.items()}
        self.writes = {
            f: [{"fact": e, "added_phrasing": False}] for f, e in self.entries.items()
        }
        self.history = {}
        self.rewrites = (
            {fid: [] for fid in self.entries} if self.router_mode == "vnext" else {}
        )
        self.log = state["log"]
        self.store.router_config = state["router_config"]
        self.store.keys = {f: e["probe"] for f, e in self.entries.items()}
        self.packed, self._delta_digest = {}, {}
        self.store.deltas = _PackedDeltaMap(self.packed)
        for fid, delta in state["deltas"].items():
            self._set_delta(fid, pack_delta(trim_rank(delta)))
        if self.router_mode == "vnext":
            self._resync_subject_index()
        else:
            self._router = None
