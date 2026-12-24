"""Per-fact adapters: the recipe of a low-rank update, its training and its storage.

The adopted adapter (prereg SS87, SS89) is rank 2 on q_proj and v_proj in all layers,
trained with LoRA+ (B at 8 times the learning rate of A) and stored in int8.
"""

from __future__ import annotations

import re

import torch

from relic.model import load_model
from relic.router import find_subject

SEED = 81
R2 = dict(r=2, targets=["q_proj", "v_proj"], layers=None, fa=False)
STORE_RANK = 16  # the store model's slot width; narrower adapters are padded into it


KEYED = "key"  # beside the modules of an "int8-rows+key" record (relic.hypernetwork)

B_MULT = 8  # LoRA+: B learns at 8 times the learning rate of A


class NonFiniteAdapter(ValueError):
    """An adapter with a NaN or an infinite value; it is never stored."""


def quantize_rows(t: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Symmetric int8 with one fp16 absmax scale per row: (int8 values, fp16 scales).

    A row whose scale is 0 in fp16 (all zeros, or an absmax that underflows) gets the
    scale 1, so its values quantize to 0. A non-finite value raises: rounding would turn
    a NaN row into zeros.
    """
    if not bool(torch.isfinite(t).all()):
        raise NonFiniteAdapter("non-finite value in an adapter tensor")
    scale = (t.float().abs().amax(dim=1, keepdim=True) / 127.0).half().float()
    scale = torch.where(scale > 0, scale, torch.ones_like(scale))
    q = (t.float() / scale).round().clamp(-127, 127).to(torch.int8)
    return q, scale.half()


def dequantize(q: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
    return q.float() * s.float()


def _int8_rows(t: torch.Tensor) -> torch.Tensor:
    """Symmetric int8 with one fp16 absmax scale per row, dequantized to fp32."""
    return dequantize(*quantize_rows(t))


def round_to(t: torch.Tensor, fmt: str) -> torch.Tensor:
    t = t.float()
    if fmt == "fp32":
        return t
    if fmt == "bf16":
        return t.bfloat16().float()
    if fmt == "fp16":
        return t.half().float()
    if fmt == "int8":
        return _int8_rows(t)
    raise ValueError(fmt)


def _lora_config(spec: dict):
    from peft import LoraConfig

    kw = dict(
        r=spec["r"],
        lora_alpha=2 * spec["r"],
        lora_dropout=0.0,
        target_modules=spec["targets"],
        task_type="CAUSAL_LM",
    )
    if spec["layers"] is not None:
        kw["layers_to_transform"] = spec["layers"]
    return LoraConfig(**kw)


def make_variant(base, spec, seed=SEED):
    from peft import get_peft_model

    torch.manual_seed(seed)
    m = get_peft_model(base, _lora_config(spec))
    if spec["fa"]:
        for n, p in m.named_parameters():
            if "lora_A" in n:
                p.requires_grad_(False)
    return m


def get_delta(m, adapter_name: str | None = None) -> dict:
    params = dict(m.named_parameters())
    needle = f"lora_A.{adapter_name}" if adapter_name else "lora_A"
    out = {}
    for n, p in params.items():
        if needle not in n:
            continue
        b_name = n.replace("lora_A", "lora_B")
        norm_name = n.replace(f".{adapter_name}.", ".default.") if adapter_name else n
        out[norm_name] = {
            "A": p.detach().float().cpu().clone(),
            "B": params[b_name].detach().float().cpu().clone(),
        }
    return out


def _supports_inplace_peft(store, proj) -> bool:
    """True when `store.model` is a PEFT model that can train a temp adapter in place."""
    if proj is not None or not getattr(store, "use_inplace_train", True):
        return False
    m = getattr(store, "model", None)
    return all(
        callable(getattr(m, attr, None))
        for attr in ("add_adapter", "set_adapter", "delete_adapter", "disable_adapter")
    )


def set_delta(m, delta=None) -> None:
    with torch.no_grad():
        for n, p in m.named_parameters():
            if "lora_A" in n:
                key, k = n, "A"
            elif "lora_B" in n:
                key, k = n.replace("lora_B", "lora_A"), "B"
            else:
                continue
            if delta is None:
                p.zero_()
            else:
                p.copy_(delta[key][k].to(p.device, p.dtype))


def _layer(name: str) -> int:
    return int(re.search(r"\.layers\.(\d+)\.", name).group(1))


def _train_on_model(
    store, m, pairs, b_mult=8, adapter_name: str | None = None, batched: bool = False
) -> dict:
    a_needle = f"lora_A.{adapter_name}" if adapter_name else "lora_A"
    b_needle = f"lora_B.{adapter_name}" if adapter_name else "lora_B"
    a = [p for n, p in m.named_parameters() if a_needle in n and p.requires_grad]
    b = [p for n, p in m.named_parameters() if b_needle in n and p.requires_grad]
    groups = [{"params": b, "lr": b_mult * store.lr}]
    if a:
        groups.insert(0, {"params": a, "lr": store.lr})
    opt = torch.optim.AdamW(groups)
    dev = next(m.parameters()).device
    m.eval()
    if m is getattr(store, "model", None) and hasattr(store, "_cached_base_logits"):
        store._base_logits = [
            t.to(dev) for t in store._cached_base_logits(store.kl_prompts)
        ]
    else:
        with torch.no_grad(), m.disable_adapter():
            store._base_logits = store._logits_batch(m, store.kl_prompts)

    # Pre-tokenize training pairs and KL anchors once before the epoch loop
    pre_kl = (
        store._prepare_anchor_batch(store.kl_prompts, dev)
        if store.kl_lambda
        and store.kl_prompts
        and hasattr(store, "_prepare_anchor_batch")
        else None
    )
    pre_batch = (
        store._prepare_pair_batch(pairs, dev)
        if batched and pairs and hasattr(store, "_prepare_pair_batch")
        else None
    )
    pre_singles = (
        [store._prepare_pair_single(u, v, dev) for u, v in pairs]
        if not batched and pairs and hasattr(store, "_prepare_pair_single")
        else None
    )

    m.train()
    for _ in range(store.steps):
        if batched:
            store._batch_step(m, opt, pairs, pre_batch=pre_batch, pre_kl=pre_kl)
        elif pre_singles is not None:
            for fid, labels in pre_singles:
                store._pair_step_prepared(m, opt, fid, labels, pre_kl=pre_kl)
        else:
            for user, assistant in pairs:
                store._pair_step(m, opt, user, assistant)
    store._base_logits = None
    m.eval()
    return get_delta(m, adapter_name=adapter_name)


def train_one(
    store,
    spec,
    pairs,
    b_mult=8,
    seed=SEED,
    init=None,
    proj=None,
    batched: bool = False,
):
    """b_mult: B learning rate as a multiple of A's (8 = LoRA+, 1 = baseline).

    init: a delta of the variant's shape to start from instead of a fresh LoRA (SS151).
    proj: {layer: P}, lora_A sees P x and the returned A is A P (SS153).
    batched: when True, trains all pairs and KL prompts in one padded batch per epoch.
    """
    if _supports_inplace_peft(store, proj):
        m = store.model
        adapter_name = "__train__"
        if adapter_name in getattr(m, "peft_config", {}):
            m.delete_adapter(adapter_name)
        torch.manual_seed(seed)
        m.add_adapter(adapter_name, _lora_config(spec))
        try:
            m.set_adapter(adapter_name)
            if spec["fa"]:
                for n, p in m.named_parameters():
                    if f"lora_A.{adapter_name}" in n:
                        p.requires_grad_(False)
            if init is not None:
                with torch.no_grad():
                    for n, p in m.named_parameters():
                        if f"lora_A.{adapter_name}" in n:
                            key = n.replace(f".{adapter_name}.", ".default.")
                            p.copy_(init[key]["A"].to(p.device, p.dtype))
                        elif f"lora_B.{adapter_name}" in n:
                            key = n.replace("lora_B", "lora_A").replace(
                                f".{adapter_name}.", ".default."
                            )
                            p.copy_(init[key]["B"].to(p.device, p.dtype))
            return _train_on_model(
                store,
                m,
                pairs,
                b_mult=b_mult,
                adapter_name=adapter_name,
                batched=batched,
            )
        finally:
            if "default" in getattr(m, "peft_config", {}):
                m.set_adapter("default")
            if adapter_name in getattr(m, "peft_config", {}):
                m.delete_adapter(adapter_name)

    base = load_model(store.model_name)[1]
    m = make_variant(base, spec, seed)
    if init is not None:
        set_delta(m, init)
    hooks = []
    m_dev = next(m.parameters()).device
    for n, mod in m.named_modules() if proj is not None else ():
        if n.endswith("lora_A.default"):
            P = proj[_layer(n)].to(m_dev)
            hooks.append(
                mod.register_forward_pre_hook(
                    lambda _m, x, P=P: ((x[0].float() @ P).to(x[0].dtype),)
                )
            )
    delta = _train_on_model(store, m, pairs, b_mult=b_mult, batched=batched)
    for h in hooks:
        h.remove()
    for n, ab in delta.items() if proj is not None else ():
        ab["A"] = ab["A"] @ proj[_layer(n)].cpu()
    del m, base
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return delta


def narrow(delta: dict, r: int = 2) -> dict:
    """The first r rank components of a padded adapter (moved from notless_eval, SS145)."""
    return {
        n: {"A": ab["A"][:r].clone(), "B": ab["B"][:, :r].clone()}
        for n, ab in delta.items()
    }


def trim_rank(delta: dict) -> dict:
    """Drop trailing rank components that are zero in every module: lossless `narrow`."""
    r = 1
    for ab in delta.values():
        used = (ab["A"] != 0).any(dim=1) | (ab["B"] != 0).any(dim=0)
        idx = used.nonzero()
        if len(idx):
            r = max(r, int(idx[-1]) + 1)
    return narrow(delta, r)


def exact_rows(t: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor] | None:
    """(int8 values, fp16 scales) that dequantize to exactly `t`, or None if none exist.

    Requantizing a dequantized row does not always give back its own values: when the
    fp16 scale is subnormal its rounding can leave the largest value below 127. If a row
    was q * s with |q| <= 127 and s in fp16, its absmax is |q_max| * s, so s is found as
    absmax / k for k = |q_max|; the search tries k = 127 first, the scale of quantize_rows.
    Signed zeros compare equal: -0.0 and 0.0 store as the same int8 0.
    """
    t = t.float()
    if t.shape[0] > 1 and exact_rows(t[:1]) is None:
        return None
    absmax = t.abs().amax(dim=1, keepdim=True)
    done = absmax == 0
    q_out = torch.zeros(t.shape, dtype=torch.int8)
    s_out = torch.ones(absmax.shape, dtype=torch.float16)
    for k in range(127, 0, -1):
        if bool(done.all()):
            break
        s = (absmax / k).half()
        sf = s.float()
        ok = sf > 0
        q = (t / torch.where(ok, sf, torch.ones_like(sf))).round()
        exact = ok & (q.abs() <= 127).all(1, keepdim=True)
        exact &= (q * sf == t).all(1, keepdim=True)
        new = exact & ~done
        q_out = torch.where(new, q.to(torch.int8), q_out)
        s_out = torch.where(new, s, s_out)
        done |= exact
    return (q_out, s_out) if bool(done.all()) else None


def pack_int8(delta: dict) -> dict:
    """The int8 record of a trained adapter: quantize_rows applied to each tensor."""
    tensors = {}
    for n, ab in delta.items():
        qa, sa = quantize_rows(ab["A"])
        qb, sb = quantize_rows(ab["B"])
        tensors[n] = {"qA": qa, "sA": sa, "qB": qb, "sB": sb}
    return {"format": "int8-rows", "tensors": tensors}


def pack_delta(delta: dict) -> dict:
    """The stored record of an adapter: int8 rows where that is exact, else fp32.

    Never lossy: a delta is packed in int8 only if every tensor dequantizes to itself.
    """
    rows = {n: (exact_rows(ab["A"]), exact_rows(ab["B"])) for n, ab in delta.items()}
    if all(a is not None and b is not None for a, b in rows.values()):
        return {
            "format": "int8-rows",
            "tensors": {
                n: {"qA": a[0], "sA": a[1], "qB": b[0], "sB": b[1]}
                for n, (a, b) in rows.items()
            },
        }
    return {
        "format": "fp32",
        "tensors": {
            n: {"A": ab["A"].float().clone(), "B": ab["B"].float().clone()}
            for n, ab in delta.items()
        },
    }


def unpack_delta(packed: dict) -> dict:
    """The narrow fp32 adapter of a stored record."""
    if packed["format"] in ("int8-rows", "int8-rows+key"):
        return {
            n: {"A": dequantize(t["qA"], t["sA"]), "B": dequantize(t["qB"], t["sB"])}
            for n, t in packed["tensors"].items()
            if n != KEYED
        }
    if packed["format"] == "fp32":
        return {
            n: {"A": t["A"].clone(), "B": t["B"].clone()}
            for n, t in packed["tensors"].items()
        }
    raise ValueError(f"unknown adapter format {packed['format']!r}")


_DTYPES = {str(t): t for t in (torch.int8, torch.float16, torch.float32)}


def record_to_blob(packed: dict) -> dict:
    """A stored record as one byte buffer and an index, for writing to a file.

    torch.save frames every tensor on its own; a record has 224 of them, so one buffer
    keeps the file within a few hundred bytes of the record's size.
    """
    index, parts, offset = [], [], 0
    for n in sorted(packed["tensors"]):
        for k in sorted(packed["tensors"][n]):
            t = packed["tensors"][n][k].contiguous()
            raw = t.view(torch.uint8).reshape(-1)
            index.append((n, k, str(t.dtype), tuple(t.shape), offset))
            parts.append(raw)
            offset += raw.numel()
    blob = torch.cat(parts) if parts else torch.zeros(0, dtype=torch.uint8)
    return {"format": packed["format"], "index": index, "blob": blob}


def blob_to_record(stored: dict) -> dict:
    tensors: dict = {}
    blob = stored["blob"]
    for n, k, dtype, shape, offset in stored["index"]:
        dtype = _DTYPES[dtype]
        size = dtype.itemsize
        for dim in shape:
            size *= dim
        t = blob[offset : offset + size].clone().view(dtype).reshape(shape)
        tensors.setdefault(n, {})[k] = t
    return {"format": stored["format"], "tensors": tensors}


def packed_nbytes(packed: dict) -> int:
    """Bytes of the tensor data of a stored record, without the file's framing."""
    return sum(
        t.numel() * t.element_size()
        for ts in packed["tensors"].values()
        for t in ts.values()
    )


def int8_delta(delta: dict) -> dict:
    return {
        n: {"A": round_to(ab["A"], "int8"), "B": round_to(ab["B"], "int8")}
        for n, ab in delta.items()
    }


def pad(delta: dict, r: int = STORE_RANK) -> dict:
    """A narrow adapter in the store's layout; B @ A and the LoRA scale are unchanged."""
    out = {}
    for n, ab in delta.items():
        a, b = ab["A"], ab["B"]
        pa = torch.zeros(r, a.shape[1], dtype=a.dtype)
        pb = torch.zeros(b.shape[0], r, dtype=b.dtype)
        pa[: a.shape[0]] = a
        pb[:, : b.shape[1]] = b
        out[n] = {"A": pa, "B": pb}
    return out


def _model_device(model):
    params_fn = getattr(model, "parameters", None)
    if callable(params_fn):
        first = next(params_fn(), None)
        if first is not None:
            return first.device
    dev = getattr(model, "device", None)
    if dev is not None:
        return dev
    return "cuda:0" if torch.cuda.is_available() else "cpu"


def train_adapter_packed(
    store,
    pairs: list,
    seed: int = SEED,
    init=None,
    proj=None,
    batched: bool = False,
) -> dict:
    """The adopted adapter for one fact, as it is stored: rank 2, int8 rows.

    Uses in-place PEFT adapter training on `store.model` when available (no 3 GB
    base-model reload or CPU roundtrip per rung); falls back to parking `store.model`
    on CPU when a separate base model load is needed (e.g., `proj` hooks).
    """
    kw = {"b_mult": B_MULT, "seed": seed, "init": init, "proj": proj}
    if batched:
        kw["batched"] = True
    if _supports_inplace_peft(store, proj):
        delta = train_one(store, R2, pairs, **kw)
        return pack_int8(delta)
    orig_dev = _model_device(store.model)
    store.model.to("cpu")
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    try:
        delta = train_one(store, R2, pairs, **kw)
        return pack_int8(delta)
    finally:
        store.model.to(orig_dev)


def train_adapter(store, pairs: list, seed: int = SEED, init=None, proj=None) -> dict:
    """The adopted adapter for one fact, ready for the store."""
    return pad(unpack_delta(train_adapter_packed(store, pairs, seed, init, proj)))


# SS126: phrasings the base model writes from the subject and the edit prompt alone
REWRITE_SYSTEM = "You rewrite prompts."
REWRITE_USER = (
    "Rewrite the following incomplete sentence or question in three different ways that "
    'ask for the same information. Keep the name "{subject}" exactly as written. Write one '
    "rewrite per line, without numbering.\n\n{probe}"
)
N_REWRITES = 3
_BULLET = re.compile(r"^\s*(?:[-*•]|\d+[.)])\s*")

# SS136: tried in order, and the first adapter under the divergence limit is stored:
# (name, adapter seed, KL weight, trained on the rewrites)
LADDER = (
    ("A1", 126, 1.0, True),
    ("R1", 127, 1.0, True),
    ("L2", 126, 2.0, True),
    ("L4", 126, 4.0, True),
    ("L8", 126, 8.0, True),
    ("L16", 126, 16.0, True),
    ("A0", 126, 1.0, False),
)


def parse_rewrites(text: str, probe: str, subject: str) -> list[str]:
    out = []
    for line in text.splitlines():
        line = _BULLET.sub("", line).strip().strip('"').strip()
        if not line or line == probe.strip() or line in out:
            continue
        if find_subject(line, subject) is None:
            continue
        out.append(line)
        if len(out) == N_REWRITES:
            break
    return out


def fact_pairs(fact: dict) -> list[tuple[str, str]]:
    return [(fact["teach"], f"Noted: {fact['teach']}"), (fact["probe"], fact["answer"])]
