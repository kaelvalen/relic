"""One pass over a text writes it as a small weight part, with the key that opens it.

`Parts` holds the network of prereg SS176 on a store's model. `write` reads a text once and
returns a stored record: A and B of a rank-2 update of mlp.down_proj in layers FIRST to
LAST-1, and a key. While `on`, every record it is given is in the model at once, and a prompt
opens the parts whose key matches its own tokens. A prompt that opens none runs through the
unmodified model. No text of a fact is kept or shown to the model.

weightsmith/export.py trains the three modules below from this source.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
from collections import OrderedDict
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

from relic.adapters import KEYED, pack_int8, unpack_delta


class Reader(nn.Module):
    """Learned queries read the text's token states. Out: one flat summary."""

    def __init__(self, dim: int, width: int, latents: int, heads: int = 4):
        super().__init__()
        self.heads = heads
        self.queries = nn.Parameter(torch.randn(latents, width) * 0.02)
        self.norm = nn.LayerNorm(dim)
        self.k = nn.Linear(dim, width)
        self.v = nn.Linear(dim, width)
        self.norm2 = nn.LayerNorm(width)
        self.mlp = nn.Sequential(
            nn.Linear(width, 4 * width), nn.GELU(), nn.Linear(4 * width, width)
        )
        self.norm3 = nn.LayerNorm(width)

    def forward(self, text, mask):
        B, S, _ = text.shape
        L, W = self.queries.shape
        h = self.norm(text.float())
        q = self.queries.expand(B, L, W).view(B, L, self.heads, -1).transpose(1, 2)
        k = self.k(h).view(B, S, self.heads, -1).transpose(1, 2)
        v = self.v(h).view(B, S, self.heads, -1).transpose(1, 2)
        z = F.scaled_dot_product_attention(
            q.to(v.dtype), k, v, attn_mask=mask.bool()[:, None, None, :]
        )
        z = z.transpose(1, 2).reshape(B, L, W)
        z = z + self.mlp(self.norm2(z))
        return self.norm3(z).reshape(B, L * W)


class Key(nn.Module):
    """The text writes one key per token and how much each matters; a prompt opens the
    part if its tokens match them.

    A soft minimum over the text's tokens: a prompt that shares the relation but not the
    subject stays out. fits[i, j]: prompt i against the part of text j, above 0 it opens.
    Trained by weightsmith/key.py; the graph only uses it.
    """

    def __init__(self, dim: int, width: int, skip: int):
        super().__init__()
        self.norm_text, self.norm_prompt = nn.LayerNorm(dim), nn.LayerNorm(dim)
        self.text, self.prompt = nn.Linear(dim, width), nn.Linear(dim, width)
        self.matters = nn.Linear(dim, 1)
        self.scale = nn.Parameter(torch.tensor(10.0))
        self.bias = nn.Parameter(torch.tensor(-6.0))
        self.strict = nn.Parameter(torch.tensor(5.0))
        self.skip = skip  # the chat's first tokens, the same in every prompt

    def write(self, text, mask):
        h = self.norm_text(text.float())
        matters = self.matters(h)[..., 0].masked_fill(mask == 0, -1e9)
        return F.normalize(self.text(h), dim=-1), matters.softmax(-1)

    def ask(self, prompt, last):
        at = torch.arange(prompt.shape[1], device=prompt.device)
        q = F.normalize(self.prompt(self.norm_prompt(prompt.float())), dim=-1)
        return q * ((at >= self.skip) & (at <= last[:, None]))[..., None]

    def pool(self, match, matters):
        low = torch.logsumexp((matters + 1e-9).log() - self.strict * match, -1)
        return self.scale * -low / self.strict + self.bias

    def score(self, key, matters, prompt, last):
        q, out = self.ask(prompt, last), []
        # thousands of parts would not fit at once
        for k, w in zip(key.split(128), matters.split(128)):
            out.append(self.pool(torch.einsum("nsd,ftd->nfts", q, k).amax(-1), w))
        return torch.cat(out, 1)

    def forward(self, text, mask, prompt, at):
        device = "cuda" if text.is_cuda else "cpu"
        with torch.no_grad(), torch.autocast(device, enabled=False):
            return self.score(*self.write(text, mask), prompt, at[:, 0])


class Writer(nn.Module):
    """Summary -> A and B of one layer's low-rank part. B starts at zero."""

    outputs = ("a", "b")

    def __init__(self, summary: int, neck: int, d_in: int, d_out: int, rank: int):
        super().__init__()
        self.d_in, self.rank = d_in, rank
        self.neck = nn.Linear(summary, neck)
        self.head_a = nn.Linear(neck, rank * d_in)
        self.head_b = nn.Linear(neck, d_out * rank)
        nn.init.normal_(self.head_a.weight, std=1e-3)
        nn.init.uniform_(self.head_a.bias, -(d_in**-0.5), d_in**-0.5)
        nn.init.zeros_(self.head_b.weight)
        nn.init.zeros_(self.head_b.bias)

    def forward(self, z):
        z, on = z[..., :-1], z[..., -1:]
        h = F.gelu(self.neck(z))
        a = self.head_a(h).unflatten(-1, (self.rank, self.d_in))
        b = (self.head_b(h) * on).unflatten(-1, (-1, self.rank))
        # parts that are on together add up: one part of their joint rank
        return {"a": a.flatten(1, 2), "b": b.transpose(1, 2).flatten(2)}


class _Stop(Exception):
    """Ends a forward pass at the layer the reader sees."""


def _name(layer: int) -> str:
    return f"base_model.model.model.layers.{layer}.mlp.down_proj.lora_A.default.weight"


def shape_of(path) -> dict:
    """What a network's file says of itself: the model it writes for, its layers and sizes."""
    from safetensors import safe_open

    with safe_open(path, "pt") as f:
        return json.loads(f.metadata()["shape"])


class Parts:
    """The network on one model, and the records that are on."""

    CACHE = 64  # unpacked parts kept on the device, 0.5 MB each at six layers

    def __init__(self, model, tok, path):
        from safetensors import safe_open

        self.model, self.tok = model, tok
        self.sha256 = hashlib.sha256(Path(path).read_bytes()).hexdigest()
        shape = shape_of(path)
        with safe_open(path, "pt") as f:
            state = {k: f.get_tensor(k) for k in f.keys()}
        name = getattr(model.config, "_name_or_path", None)
        if name != shape["model"]:
            raise ValueError(f"{path} writes for {shape['model']}, not for {name}")
        self.system = shape["system"]
        # Qwen's state of the first token is the same for any text, so a key written from it
        # cannot tell the first word; a newer network's key reads the text after this
        self.before_key = shape.get("before_key", "")
        # training/train.py: the reader reads after it as well, in the same pass
        self.before = shape.get("before", "")
        self.read, self.layers = shape["read"], range(shape["first"], shape["last"])
        dim, hidden = model.config.hidden_size, model.config.intermediate_size
        summary = shape["latents"] * shape["width"]
        self.net = nn.ModuleDict(
            {
                "reader": Reader(dim, shape["width"], shape["latents"]),
                "key": Key(dim, shape["key_width"], shape["skip"]),
                "writers": nn.ModuleList(
                    Writer(summary, shape["neck"], hidden, dim, shape["rank"])
                    for _ in self.layers
                ),
            }
        )
        self.net.load_state_dict(state)
        self.net.to(model.device).float().eval().requires_grad_(False)
        self._on = False
        self.fids: list[str] = []  # the entry of each row of the two tensors below
        self._digests: dict[str, str] = {}
        self._records: dict[str, dict] = {}
        self._k = self._w = None
        self._cache: OrderedDict[str, list] = OrderedDict()
        self._seen: dict[tuple, torch.Tensor] = {}
        self.scores = self._ab = self._mask = None
        self.opened: list[list[str]] = []  # per prompt, best first; the first one acts
        base = model.get_base_model() if hasattr(model, "get_base_model") else model
        self.core = base.model
        self.core.register_forward_pre_hook(self._keep_mask, with_kwargs=True)
        self.core.layers[self.layers[0]].register_forward_pre_hook(
            self._choose, with_kwargs=True
        )
        # a trained part may reach layers the network does not write; none below the key's,
        # which has not chosen by then
        self._served = {
            _name(n): n for n in range(self.layers[0], len(self.core.layers))
        }
        for n in self._served.values():
            self.core.layers[n].mlp.down_proj.register_forward_hook(
                lambda _m, args, out, n=n: self._add(n, args[0], out)
            )

    # -- writing ----------------------------------------------------------
    def _plain(self):
        off = getattr(self.model, "disable_adapter", None)
        return off() if callable(off) else contextlib.nullcontext()

    def _ids(self, text: str) -> torch.Tensor:
        return self.tok(text, add_special_tokens=False, return_tensors="pt")[
            "input_ids"
        ]

    @torch.no_grad()
    def _states_at(self, layer: int, ids: torch.Tensor) -> torch.Tensor:
        """The token states that enter `layer` of the unmodified model."""
        seen = []

        def stop(_m, args, kwargs):
            seen.append(args[0] if args else kwargs["hidden_states"])
            raise _Stop

        hook = self.core.layers[layer].register_forward_pre_hook(stop, with_kwargs=True)
        try:
            with self._plain(), contextlib.suppress(_Stop):
                self.core(input_ids=ids.to(self.model.device), use_cache=False)
        finally:
            hook.remove()
        return seen[0]

    def _after(self, before: str, ids: torch.Tensor) -> torch.Tensor:
        """The text's token states where the network reads, with `before` in front of it."""
        if not before:
            return self._states_at(self.read, ids)
        first = self._ids(before)
        h = self._states_at(self.read, torch.cat([first, ids], 1))
        return h[:, first.shape[1] :]

    @torch.no_grad()
    def write(self, text: str) -> dict:
        """The record of one text: int8 rows of A and B per layer, and its key in fp16."""
        if self._on:
            raise RuntimeError("write while parts are on")
        ids = self._ids(text)
        if ids.shape[1] == 0:
            raise ValueError("the text is empty")
        h = self._after(self.before, ids)
        mask = torch.ones(ids.shape, device=h.device)
        z = self.net["reader"](h, mask)
        z = torch.cat([z, z.new_ones(1, 1)], -1)[:, None]
        delta = {}
        for n, writer in zip(self.layers, self.net["writers"]):
            ab = writer(z)
            delta[_name(n)] = {"A": ab["a"][0], "B": ab["b"][0]}
        if self.before_key:
            h = self._after(self.before_key, ids)
        key, matters = self.net["key"].write(h, mask)
        record = with_key(pack_int8(delta), key[0].half(), matters[0].half())
        for ts in record["tensors"].values():
            ts.update({k: t.cpu() for k, t in ts.items()})
        return record

    # -- serving ----------------------------------------------------------
    def sync(self, records, digests: dict[str, str]) -> None:
        """Hold exactly these records: `digests` is {entry: digest of its record}."""
        if digests == self._digests:
            return
        for fid in [f for f, d in self._digests.items() if digests.get(f) != d]:
            self._drop(fid)
        for fid in sorted(digests.keys() - self._digests.keys()):
            record = records[fid]
            if KEYED in record["tensors"]:  # a part without a key never opens
                self._put(fid, record)
            self._digests[fid] = digests[fid]

    def _put(self, fid: str, record: dict) -> None:
        k, w = (record["tensors"][KEYED][x].float() for x in ("k", "w"))
        n, long = len(self.fids), k.shape[0]
        have = (0, 0) if self._k is None else self._k.shape[:2]
        if n == have[0] or long > have[1]:
            size = (max(64, 2 * n) if n == have[0] else have[0], max(long, have[1]))
            grown_k = torch.zeros(*size, k.shape[1], device=self.model.device)
            grown_w = torch.zeros(*size, device=self.model.device)
            if n:
                grown_k[:n, : have[1]] = self._k[:n]
                grown_w[:n, : have[1]] = self._w[:n]
            self._k, self._w = grown_k, grown_w
        self._k[n, :long], self._w[n, :long] = k.to(self._k), w.to(self._w)
        self.fids.append(fid)
        self._records[fid] = record

    def _drop(self, fid: str) -> None:
        self._cache.pop(self._digests.pop(fid), None)
        self._ab = None
        if self._records.pop(fid, None) is None:
            return
        row, last = self.fids.index(fid), len(self.fids) - 1
        self.fids[row] = self.fids[last]  # the last row takes the free place
        self._k[row], self._w[row] = self._k[last], self._w[last]
        self._k[last], self._w[last] = 0, 0
        self.fids.pop()

    @torch.no_grad()
    def opens(self, record: dict, prompts, keep: bool = False) -> list[bool]:
        """Which prompts ([1, T] token ids) the record's key opens for.

        `keep`: read the prompts' states only once; no part acts below the key's layer. For
        fixed prompts, not for those of a fact, which must leave with it.
        """
        k, w = (x[None].float().to(self.model.device) for x in key_of(record))
        out = []
        for ids in prompts:
            name = tuple(ids[0].tolist())
            h = self._seen.get(name)
            if h is None:
                h = self._states_at(self.layers[0], ids)
                if keep:
                    self._seen[name] = h
            last = torch.tensor([h.shape[1] - 1], device=h.device)
            out.append(self.net["key"].score(k, w, h, last))
        return (torch.cat(out)[:, 0] > 0).tolist()

    @contextlib.contextmanager
    def on(self, records, digests: dict[str, str]):
        """Every record in the model at once; of those a prompt opens, the best one acts."""
        self.sync(records, digests)
        self._on = True
        try:
            with self._plain():
                yield self
        finally:
            self._on = False
            self._ab = self._mask = None

    def _keep_mask(self, _module, _args, kwargs):
        self._mask = kwargs.get("attention_mask")

    def _aligned(self, h):
        """Prompt states that start at 0, as the key was trained, and their last place."""
        mask = self._mask
        if not torch.is_tensor(mask) or mask.dim() != 2 or bool(mask.all()):
            return h, torch.full((len(h),), h.shape[1] - 1, device=h.device)
        first = mask.long().argmax(1).tolist()  # padded on the left or on the right
        h = torch.stack([x.roll(-n, 0) for x, n in zip(h, first)])
        return h, mask.sum(1) - 1

    def _choose(self, _module, args, kwargs):
        if not self._on:
            return
        h = args[0] if args else kwargs["hidden_states"]
        if h.shape[1] == 1:
            return  # tokens written after the prompt: the choice stands
        fids = self.fids
        n, self._ab = len(fids), None
        self.scores, self.opened = None, [[] for _ in h]
        if n:
            h, last = self._aligned(h)
            self.scores = self.net["key"].score(self._k[:n], self._w[:n], h, last).cpu()
            for i, j in (self.scores > 0).nonzero().tolist():
                self.opened[i].append((-float(self.scores[i, j]), fids[j]))
            # best first; by name on a tie, so the order of the writes does not matter
            self.opened = [[f for _, f in sorted(row)] for row in self.opened]
        # only the best one acts: two facts with nearly the same name open together, and
        # their sum often says the other's answer
        best = [row[0] if row else None for row in self.opened]
        used = sorted({f for f in best if f is not None})
        if not used:
            return
        parts = [self._unpacked(f) for f in used]
        gate = torch.tensor([[float(f == b) for f in used] for b in best])
        gate = gate.to(self.model.device)
        self._ab = {}
        for layer in self._served.values():
            has = [i for i, part in enumerate(parts) if layer in part]
            if has:
                a, b = (torch.stack(t) for t in zip(*(parts[i][layer] for i in has)))
                self._ab[layer] = a, b, gate[:, has]

    def _unpacked(self, fid: str) -> dict:
        """{layer: (A, B)} of one part; a layer that is not served is a KeyError."""
        digest = self._digests[fid]
        if digest not in self._cache:
            delta = unpack_delta(self._records[fid])
            dev = self.model.device
            self._cache[digest] = {
                self._served[name]: (ab["A"].to(dev), ab["B"].to(dev))
                for name, ab in delta.items()
            }
        self._cache.move_to_end(digest)
        if len(self._cache) > self.CACHE:
            self._cache.popitem(last=False)
        return self._cache[digest]

    def _add(self, layer: int, h, out):
        if not self._on or self._ab is None or layer not in self._ab:
            return out
        a, b, gate = self._ab[layer]
        # in fp32, rounded once, as peft serves it (entry 150)
        x = torch.einsum("fri,bti->btfr", a, h.float()) * gate[:, None, :, None]
        return (out.float() + 2.0 * torch.einsum("for,btfr->bto", b, x)).to(out.dtype)


def with_key(record: dict, k: torch.Tensor, w: torch.Tensor) -> dict:
    """The record of a part together with the key that opens it."""
    return {
        "format": "int8-rows+key",
        "tensors": {**record["tensors"], KEYED: {"k": k, "w": w}},
    }


def key_of(record: dict) -> tuple[torch.Tensor, torch.Tensor]:
    return record["tensors"][KEYED]["k"], record["tensors"][KEYED]["w"]
