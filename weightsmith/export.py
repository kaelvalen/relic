"""RELIC's hypernetwork as a Weightsmith project: text in, a removable weight part out.

    .venv/bin/python weightsmith/export.py              # data, weights, job.json and the project
    .venv/bin/python weightsmith/export.py --graph-only # job.json and the project again
    ~/weightsmith/.venv/bin/python weightsmith/cache.py # then, for the variant fast-training

The graph runs the frozen Qwen2.5-1.5B-Instruct once per batch:

  text, prompt -> layers 0-13 (frozen) -> the text's token states go to the reader
  reader -> one summary -> a writer per layer 20-25 -> A, B of a rank-2 part on mlp.down_proj
  prompt -> layers 14-19 -> layers 20-27 twice in one batch: with the part, and without it

  text -> a key; a part is on only for prompts whose tokens match its key

The loss has three terms: the answer under prompts about the text (CrossEntropy), the KL to
the model without the part on prompts the text says nothing about, and the key's own loss, to
open for the first and stay shut for the second. Entry 152 failed on the KL with two anchor
prompts for all facts; here every fact brings its own.

The project has two variants: reader-writer is the whole network, fast-training the same one
with the frozen layers precomputed. Train the second.

The first 1000 facts and the 100 unseen ones are the draw of entry 151; 3000 more train the
network since 1000 were learned by heart. The unseen ones are the file's last rows and so the
validation set. The 3000 leave out the pinned sets fresh170 and fresh175, but entry 151's draw
does not: 47 of their 800 facts are trained on. An exam must use pinned.json, which drops them.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import random
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
WEIGHTSMITH = Path.home() / "weightsmith"
STORE = Path.home() / ".weightsmith"
sys.path[:0] = [
    str(REPO),
    str(REPO / "experiments/sandbox/live_learning/confirm"),
    *(str(WEIGHTSMITH / d) for d in ("core", "importers")),
]

MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
SYSTEM = "Answer briefly."
SLUG = "relic-hypernetwork"
READ, FIRST, LAST = 14, 20, 26  # the reader sees layer 14; layers 20 to 25 get a part
RANK, LATENTS, WIDTH, NECK = 2, 8, 256, 128
PASSES = 10  # over the training rows, before their order repeats
KEY_WIDTH, STRANGERS = 128, 256
PLACES = 4  # parts on at once in training, at most
T_TEXT = 20  # the longest text
T, K = 64, 8  # tokens per row, and positions per row that a loss reads
KEEP_WEIGHT = 2.0  # half of the rows carry the KL, so their mean is halved
POOL, UNSEEN, SEED = 4000, 100, 149
FIRST_POOL = 1000  # entry 151; the unseen facts follow these in its draw
BATCH = 12  # two of each kind of prompt
KINDS = ("edit", "paraphrase", "teach", "same_subject", "same_relation", "unrelated")

READER = '''class Reader(nn.Module):
    """Learned queries read the text's token states; padding is masked. Out: one flat summary."""

    def __init__(self, dim: int, width: int, latents: int, heads: int = 4):
        super().__init__()
        self.heads = heads
        self.queries = nn.Parameter(torch.randn(latents, width) * 0.02)
        self.norm = nn.LayerNorm(dim)
        self.k = nn.Linear(dim, width)
        self.v = nn.Linear(dim, width)
        self.norm2 = nn.LayerNorm(width)
        self.mlp = nn.Sequential(nn.Linear(width, 4 * width), nn.GELU(), nn.Linear(4 * width, width))
        self.norm3 = nn.LayerNorm(width)

    def forward(self, text, mask):
        B, S, _ = text.shape
        L, W = self.queries.shape
        h = self.norm(text.float())
        q = self.queries.expand(B, L, W).view(B, L, self.heads, -1).transpose(1, 2)
        k = self.k(h).view(B, S, self.heads, -1).transpose(1, 2)
        v = self.v(h).view(B, S, self.heads, -1).transpose(1, 2)
        z = F.scaled_dot_product_attention(q.to(v.dtype), k, v, attn_mask=mask.bool()[:, None, None, :])
        z = z.transpose(1, 2).reshape(B, L, W)
        z = z + self.mlp(self.norm2(z))
        return self.norm3(z).reshape(B, L * W)

    @staticmethod
    def infer_shape(inputs):
        return {"out": [inputs["text"][0], SUMMARY]}
'''.replace("SUMMARY", str(LATENTS * WIDTH))

KEY = '''class Key(nn.Module):
    """The text writes one key per token and how much each matters; a prompt whose tokens match them opens the part.

    fits[i, j]: prompt i against the part of text j, above 0 it opens. loss: only prompts the text answers may open it;
    the last texts of earlier batches count as strangers too, since a batch alone has too few.
    """

    outputs = ("fits", "loss")

    def __init__(self, dim: int, width: int, strangers: int):
        super().__init__()
        self.norm_text, self.norm_prompt = nn.LayerNorm(dim), nn.LayerNorm(dim)
        self.text, self.prompt = nn.Linear(dim, width), nn.Linear(dim, width)
        self.matters = nn.Linear(dim, 1)
        self.scale, self.bias = nn.Parameter(torch.tensor(10.0)), nn.Parameter(torch.tensor(-6.0))
        self.strangers = strangers
        self.seen = None  # shortcut: not in checkpoints, a resumed run fills it again within a few batches

    def write(self, text, mask):
        h = self.norm_text(text.float())
        return F.normalize(self.text(h), dim=-1), self.matters(h)[..., 0].masked_fill(mask == 0, -1e9).softmax(-1)

    def score(self, key, matters, prompt, last):
        q = F.normalize(self.prompt(self.norm_prompt(prompt.float())), dim=-1)
        after = torch.arange(prompt.shape[1], device=prompt.device) > last[:, None]
        match = torch.einsum("nsd,ftd->nfts", q, key).masked_fill(after[:, None, None], -1.0).amax(-1)
        return self.scale * (match * matters).sum(-1) + self.bias

    def forward(self, text, mask, prompt, at, keep):
        n = text.shape[0]
        with torch.autocast("cuda" if text.is_cuda else "cpu", enabled=False):
            if self.training:
                old = self.seen
                new = torch.cat([text.detach(), old[0]]) if old else text.detach(), torch.cat([mask, old[1]]) if old else mask
                self.seen = tuple(t[: self.strangers] for t in new)
                text, mask = torch.cat([text, new[0][n:]]), torch.cat([mask, new[1][n:]])
            score = self.score(*self.write(text, mask), prompt, at[:, 0])
            same = (text[:n, None] == text[None]).flatten(2).all(-1)  # rows of one fact, here or in earlier batches
            yes = same & (keep.sum(1) == 0)[:, None]
            miss = F.binary_cross_entropy_with_logits(score, yes.float(), reduction="none")
            mean = lambda where: (miss * where).sum() / where.sum().clamp(min=1)
            hardest = miss.masked_fill(same, 0.0).topk(min(8, miss.shape[1]), 1).values.mean()
            loss = mean(yes) + mean(same & ~yes) + mean(~same) + hardest
        return {"fits": score[:, :n], "loss": loss.expand(n)}

    @staticmethod
    def infer_shape(inputs):
        b = inputs["text"][0]
        return {"fits": [b, b], "loss": [b]}
'''

COMPANY = '''class Company(nn.Module):
    """Each prompt's own summary first, then those of other texts in the batch; the last column says which count.

    Training switches on 0 to 3 of the others; otherwise only the prompt's own part is on. A part that is on works
    only if its key opens for the prompt: all or nothing, as when served, with the sigmoid's gradient.
    """

    def __init__(self, places: int):
        super().__init__()
        self.places = places

    def forward(self, z, fits):
        n, p = z.shape[0], self.places
        shift = torch.zeros(p, dtype=torch.long, device=z.device)
        others = torch.zeros(n, 1, dtype=torch.long, device=z.device)
        if self.training:
            shift[1:] = torch.randperm(max(n, p) - 1, device=z.device)[: p - 1] + 1
            others = torch.randint(0, p, (n, 1), device=z.device)
        who = (torch.arange(n, device=z.device)[:, None] + shift) % n
        on = torch.arange(p, device=z.device) <= others
        soft = fits.gather(1, who).sigmoid()
        on = on * ((soft > 0.5).float() + soft - soft.detach())
        return torch.cat([z[who], on[..., None].to(z.dtype)], -1)

    @staticmethod
    def infer_shape(inputs):
        return {"out": [inputs["z"][0], PLACES, SUMMARY]}
'''.replace("PLACES", str(PLACES)).replace("SUMMARY", str(LATENTS * WIDTH + 1))

WRITER = '''class Writer(nn.Module):
    """Summary -> A and B of one layer's low-rank part. B starts at zero: at step 0 nothing changes."""

    outputs = ("a", "b")

    def __init__(self, summary: int, neck: int, d_in: int, d_out: int, rank: int):
        super().__init__()
        self.d_in, self.rank = d_in, rank
        self.neck = nn.Linear(summary, neck)
        self.head_a = nn.Linear(neck, rank * d_in)
        self.head_b = nn.Linear(neck, d_out * rank)
        nn.init.normal_(self.head_a.weight, std=1e-3)
        nn.init.uniform_(self.head_a.bias, -(d_in ** -0.5), d_in ** -0.5)
        nn.init.zeros_(self.head_b.weight)
        nn.init.zeros_(self.head_b.bias)

    def forward(self, z):
        z, on = z[..., :-1], z[..., -1:]
        h = F.gelu(self.neck(z))
        a = self.head_a(h).unflatten(-1, (self.rank, self.d_in))
        b = (self.head_b(h) * on).unflatten(-1, (-1, self.rank))
        # parts that are on together add up: one part of their joint rank
        return {"a": a.flatten(1, 2), "b": b.transpose(1, 2).flatten(2)}

    @staticmethod
    def infer_shape(inputs):
        b = inputs["z"][0]
        return {"a": [b, RANK, 8960], "b": [b, 1536, RANK]}
'''.replace("RANK", str(PLACES * RANK))

HYPER_MLP = '''class HyperMLP(nn.Module):
    """The frozen SwiGLU MLP; the first half of the batch gets + 2·B·A·h on down_proj, the second does not."""

    def __init__(self, dim: int, hidden: int):
        super().__init__()
        self.gate_proj = nn.Linear(dim, hidden, bias=False)
        self.up_proj = nn.Linear(dim, hidden, bias=False)
        self.down_proj = nn.Linear(hidden, dim, bias=False)

    def forward(self, x, a, b):
        h = F.silu(self.gate_proj(x)) * self.up_proj(x)
        out = self.down_proj(h)
        n = a.shape[0]
        # in fp32, rounded once, as peft serves it (entry 150)
        with torch.autocast("cuda" if x.is_cuda else "cpu", enabled=False):
            part = torch.einsum("bri,bti->btr", a.float(), h[:n].float())
            part = 2.0 * torch.einsum("bor,btr->bto", b.float(), part)
            return torch.cat([(out[:n].float() + part).to(out.dtype), out[n:]])

    @staticmethod
    def infer_shape(inputs):
        return {"out": inputs["x"]}
'''

TAKE = '''class TakePositions(nn.Module):
    """Only the positions a loss reads go to the vocabulary; full logits would not fit in 8 GB."""

    def forward(self, x, at):
        return x.gather(1, at[..., None].expand(-1, -1, x.shape[-1]))

    @staticmethod
    def infer_shape(inputs):
        x, at = inputs["x"], inputs["at"]
        return {"out": [x[0], at[1], x[2]]}
'''


def python_node(code: str, class_name: str, **init) -> dict:
    return {"code": code, "class_name": class_name, "init": init}


def frozen_layer() -> tuple[dict, dict]:
    """Qwen's config, and the importer's decoder layer with its values filled in and frozen."""
    from weightsmith_importers.hf import build_graph as import_graph
    from weightsmith_importers.hf import read_config, resolve

    cfg = read_config(resolve(MODEL))
    base = import_graph(cfg)
    layers = next(n for n in base["nodes"] if n["type"] == "Subgraph")
    plain = copy.deepcopy(base["subgraphs"][layers["params"]["graph"]])
    # the importer's block may be parametric; these are the values it was given
    args = {**plain.get("params", {}), **layers["params"].get("args", {})}
    for n in plain["nodes"]:
        n["params"] = {
            k: args.get(v[1:], v) if isinstance(v, str) and v.startswith("$") else v
            for k, v in n.get("params", {}).items()
        }
        if "shape" in n["params"]:
            n["params"]["shape"] = [
                args.get(d[1:], d) if isinstance(d, str) and d.startswith("$") else d
                for d in n["params"]["shape"]
            ]
        if n["type"] not in ("Input", "Output", "Add"):
            n["trainable"] = False
    plain.pop("params", None)
    plain.pop("doc", None)
    return cfg, plain


def build_graph() -> dict:
    from weightsmith_core.templates import Body

    cfg, plain = frozen_layer()
    dim, hidden, vocab = cfg["hidden_size"], cfg["intermediate_size"], cfg["vocab_size"]

    hyper = copy.deepcopy(plain)
    mlp = next(n for n in hyper["nodes"] if n["id"] == "mlp")
    mlp.update(
        type="PythonModule",
        label="MLP + the written part",
        params=python_node(HYPER_MLP, "HyperMLP", dim=dim, hidden=hidden),
    )
    hyper["nodes"] += [
        {
            "id": "z",
            "type": "Input",
            "label": "summary",
            "params": {"shape": ["C", PLACES, LATENTS * WIDTH + 1]},
        },
        {
            "id": "write",
            "type": "PythonModule",
            "label": f"writer: A, B (rank {RANK})",
            "params": python_node(
                WRITER,
                "Writer",
                summary=LATENTS * WIDTH,
                neck=NECK,
                d_in=hidden,
                d_out=dim,
                rank=RANK,
            ),
        },
    ]
    hyper["edges"] = [[s, "mlp.x" if d == "mlp.in" else d] for s, d in hyper["edges"]]
    hyper["edges"] += [["z.out", "write.z"], ["write.a", "mlp.a"], ["write.b", "mlp.b"]]

    g = Body()
    ids = {"shape": ["B", T], "dtype": "i64"}
    g.add("text", "Input", "the text to learn", field="text", **ids)
    g.add("prompt", "Input", "chat prompt and reply", field="x", **ids)
    # Stack and Flatten, not Concat: Concat calls the size B+B, which Chunk cannot halve
    g.add("pair", "Stack", dim=0)
    g.add("both", "Flatten", "one batch: texts, then prompts", start_dim=0, end_dim=1)
    g.add("embed", "Embedding", "embed_tokens", num=vocab, dim=dim, trainable=False)
    g.add(
        "low",
        "Subgraph",
        f"layers 0-{READ - 1}, frozen",
        graph="qwen2_layer",
        repeat=READ,
    )
    g.add("split", "Chunk", "texts | prompts", dim=0)
    g.add("text_mask", "Input", "text, not padding", field="text_mask", **ids)
    g.add(
        "reader",
        "PythonModule",
        "reader",
        **python_node(READER, "Reader", dim=dim, width=WIDTH, latents=LATENTS),
    )
    g.add(
        "mid",
        "Subgraph",
        f"layers {READ}-{FIRST - 1}, frozen",
        graph="qwen2_layer",
        repeat=FIRST - READ,
    )
    g.add("twice", "Repeat", "with the part | without it", repeats=[2, 1, 1])
    g.add(
        "hyper",
        "Subgraph",
        f"layers {FIRST}-{LAST - 1} + the written part",
        graph="hyper_layer",
        repeat=LAST - FIRST,
    )
    g.add(
        "top",
        "Subgraph",
        f"layers {LAST}-27, frozen",
        graph="qwen2_layer",
        repeat=28 - LAST,
    )
    g.add(
        "norm",
        "RMSNorm",
        "final norm",
        dim=dim,
        eps=cfg["rms_norm_eps"],
        trainable=False,
    )
    g.add(
        "at",
        "Input",
        "positions the losses read",
        field="at",
        shape=["B", K],
        dtype="i64",
    )
    g.add(
        "take", "PythonModule", "take positions", **python_node(TAKE, "TakePositions")
    )
    g.add(
        "lm_head",
        "Linear",
        "lm_head (tied)",
        **{"in": dim, "out": vocab, "bias": False, "tie_to": "embed"},
        trainable=False,
    )
    g.add("arms", "Chunk", "with the part | without it", dim=0)
    g.add("learn", "CrossEntropy", "effective: say what the text says")
    g.chain("pair", "both", "embed")
    g.wire("embed", "low.x")
    g.wire("low", "split")
    g.wire("text", "pair.a")
    g.wire("prompt", "pair.b")
    g.wire("split.a", "reader.text")
    g.wire("text_mask", "reader.mask")
    g.wire("split.b", "mid.x")
    g.wire("mid", "twice")
    g.wire("twice", "hyper.x")
    g.add(
        "company",
        "PythonModule",
        "other texts' parts, on at the same time",
        **python_node(COMPANY, "Company", places=PLACES),
    )
    g.add(
        "key",
        "PythonModule",
        "key: is this prompt about the text?",
        **python_node(KEY, "Key", dim=dim, width=KEY_WIDTH, strangers=STRANGERS),
    )
    g.wire("split.a", "key.text")
    g.wire("text_mask", "key.mask")
    g.wire("mid", "key.prompt")
    g.wire("at", "key.at")
    g.add("about", "AuxLoss", "key: open for its own questions only", weight=1.0)
    g.wire("key.loss", "about")
    g.wire("key.fits", "company.fits")
    g.wire("reader", "company.z")
    g.wire("company", "hyper.z")
    g.wire("hyper", "top.x")
    g.wire("top", "norm")
    g.wire("norm", "take.x")
    g.add("at_twice", "Repeat", repeats=[2, 1])
    g.chain("at", "at_twice")
    g.wire("at_twice", "take.at")
    g.chain("take", "lm_head", "arms")
    g.wire("arms.a", "learn.logits")
    # KL(without ‖ with) at each position, kept only on the rows the text says nothing about
    g.add("logq", "LogSoftmax", "with the part")
    g.add("logp", "LogSoftmax", "without it")
    g.add("p", "Softmax", "without it")
    g.add("ratio", "Sub")
    g.add("pointwise", "Mul")
    g.add("kl", "Reduce", "KL per position", op="sum", dim=-1)
    g.add(
        "keep",
        "Input",
        "1 where nothing may change",
        field="keep",
        shape=["B", K],
        dtype="f32",
    )
    g.add("kept", "Mul")
    g.add("harmless", "AuxLoss", "harmless: everything else stays", weight=KEEP_WEIGHT)
    g.wire("arms.a", "logq")
    g.wire("arms.b", "logp")
    g.wire("arms.b", "p")
    g.wire("logp", "ratio.a")
    g.wire("logq", "ratio.b")
    g.wire("p", "pointwise.a")
    g.wire("ratio", "pointwise.b")
    g.wire("pointwise", "kl")
    g.wire("kl", "kept.a")
    g.wire("keep", "kept.b")
    g.wire("keep", "key.keep")
    g.wire("kept", "harmless")
    return g.graph(
        "RELIC · hypernetwork (reads a text, writes a rank-2 part)",
        {"qwen2_layer": plain, "hyper_layer": hyper},
    )


def fast_graph(full: dict) -> dict:
    """The same network and loss without the layers that never change: cache.py ran them once.

    Inputs are what those layers gave: the text at layer READ, the prompt at layer FIRST, and
    the replies' final states without the part.
    """
    g = copy.deepcopy(full)
    g["name"] = "RELIC · hypernetwork, training on precomputed layers"
    gone = {"text", "prompt", "pair", "both", "embed", "low", "split", "mid", "twice"}
    gone |= {"at_twice"}
    g["nodes"] = [n for n in g["nodes"] if n["id"] not in gone]
    g["edges"] = [e for e in g["edges"] if not {x.rpartition(".")[0] for x in e} & gone]
    nodes = {n["id"]: n for n in g["nodes"]}
    nodes["text_mask"]["params"]["shape"] = ["B", T_TEXT]
    nodes["keep"]["params"]["dtype"] = "bf16"  # as the states, for the validator
    nodes["lm_head"]["params"].pop("tie_to")
    nodes["lm_head"]["label"] = "lm_head"
    dim = nodes["lm_head"]["params"]["in"]
    for i, field, label, n in (
        ("text", "text", f"the text, after layers 0-{READ - 1}", T_TEXT),
        ("prompt", "x", f"the prompt, after layers 0-{FIRST - 1}", T),
        ("base", "base", "the reply without the part, before lm_head", K),
    ):
        shape = {"shape": ["B", n, dim], "dtype": "bf16", "field": field}
        g["nodes"].append({"id": i, "type": "Input", "label": label, "params": shape})
    g["nodes"] += [
        {"id": "pair", "type": "Stack", "params": {"dim": 0}},
        {
            "id": "both",
            "type": "Flatten",
            "label": "with the part | without it",
            "params": {"start_dim": 0, "end_dim": 1},
        },
    ]
    g["edges"] = [e for e in g["edges"] if e != ["take.out", "lm_head.in"]]
    g["edges"] += [
        ["text.out", "reader.text"],
        ["text.out", "key.text"],
        ["prompt.out", "key.prompt"],
        ["prompt.out", "hyper.x"],
        ["at.out", "take.at"],
        ["take.out", "pair.a"],
        ["base.out", "pair.b"],
        ["pair.out", "both.in"],
        ["both.out", "lm_head.in"],
    ]
    return g


def draw() -> tuple[list, list, list]:
    """CounterFact facts with their records, and zsRE's (subject, question) pairs.

    In the draw's order: FIRST_POOL to train on, UNSEEN, then the rest of the training facts.
    """
    from adapter_only import CONFIRM, draw_facts
    from notless_eval import fresh170_facts, fresh175_facts

    seen = {f["subject"] for fs in draw_facts(150)[0].values() for f in fs}
    seen |= {
        f["subject"]
        for fs in draw_facts(400, seed=136, exclude=seen)[0].values()
        for f in fs
    }
    pinned = {
        f["subject"]
        for g in (fresh170_facts, fresh175_facts)
        for f in g("counterfact")[0]
    }
    # excluding the pinned facts in the draw itself would change its order, and the unseen facts
    sets, records, _ = draw_facts(POOL + UNSEEN + len(pinned), seed=SEED, exclude=seen)
    old = FIRST_POOL + UNSEEN
    kept = [
        (f, r)
        for i, (f, r) in enumerate(zip(sets["cf"], records))
        if i < old or f["subject"] not in pinned
    ][: POOL + UNSEEN]
    assert len(kept) == POOL + UNSEEN
    zsre = json.loads((CONFIRM / "raw/zsre.json").read_text())
    questions = sorted({(r["src"], r["subject"]) for r in zsre})
    return [f for f, _ in kept], [r for _, r in kept], questions


def prompts_of(facts, records, questions) -> list[list[dict]]:
    """Six prompts per fact: three the text answers, three it says nothing about.

    Two lists, the draw of entry 151 and the added facts, each with its own random numbers, so
    that the unseen facts keep their prompts whatever POOL is. "fact" is below POOL to train on.
    """
    old = FIRST_POOL + UNSEEN
    parts = []
    # a held-out fact must not lend its prompts to training, nor training to it
    for seed, groups in (
        (SEED, [range(FIRST_POOL), range(FIRST_POOL, old)]),
        (SEED + 1, [range(old, len(facts))]),
    ):
        rng = random.Random(seed)
        start, n = groups[0].start, sum(map(len, groups))
        subjects = {f["subject"] for f in facts[: groups[-1].stop]}
        pool = sorted({q for q, subject in questions if subject not in subjects})
        natural = rng.sample(pool, n)
        rows = []
        for group in groups:
            for i in group:
                f, rec = facts[i], records[i]
                rel = rec["requested_rewrite"]["relation_id"]
                other = i
                while records[other]["requested_rewrite"]["relation_id"] == rel:
                    other = rng.choice(group)
                template = records[other]["requested_rewrite"]["prompt"]
                texts = {
                    "edit": (f["probe"], f["answer"]),
                    "paraphrase": (f["paraphrase"], f["answer"]),
                    "teach": (f["teach"], f"Noted: {f['teach']}"),
                    "same_subject": (template.format(f["subject"]), None),
                    "same_relation": (rng.choice(rec["neighborhood_prompts"]), None),
                    "unrelated": (natural[i - start], None),
                }
                unseen = FIRST_POOL <= i < old
                fact = POOL + i - FIRST_POOL if unseen else i - UNSEEN * (i >= old)
                rows += [
                    {
                        "fact": fact,
                        "kind": k,
                        "relation": rel,
                        "text": f["teach"],
                        "prompt": texts[k][0],
                        "reply": texts[k][1],
                    }
                    for k in KINDS
                ]
        parts.append(rows)
    return parts


def answer_with_base(rows, tok, model) -> None:
    """The unedited model's own replies: the text the KL is read along."""
    import torch

    todo = [r for r in rows if r["reply"] is None]
    tok.padding_side = "left"
    for i in range(0, len(todo), 64):
        part = todo[i : i + 64]
        enc = tok(
            [chat(tok, r["prompt"]) for r in part],
            return_tensors="pt",
            padding=True,
            add_special_tokens=False,
        )
        with torch.no_grad():
            out = model.generate(
                **enc.to(model.device), max_new_tokens=K, do_sample=False
            )
        for r, o in zip(part, out[:, enc["input_ids"].shape[1] :]):
            r["reply"] = tok.decode(o, skip_special_tokens=True)


def chat(tok, prompt: str) -> str:
    turns = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": prompt}]
    return tok.apply_chat_template(turns, tokenize=False, add_generation_prompt=True)


def in_batches(rows, seed: int = SEED) -> list[dict]:
    """Every training batch holds BATCH different facts and each kind of prompt equally often.

    Shuffled rows would now and then give a batch with no answer to learn, whose loss is NaN.
    The facts come in fours of one relation: with other parts on, telling "Paneer can be found
    in" from "Punjab Plains can be found in" takes the subject, not only the relation.
    """
    k = len(KINDS)
    val = [r for r in rows if r["fact"] >= POOL]
    train = [r for r in rows if r["fact"] < POOL]
    facts = [train[i : i + k] for i in range(0, len(train), k)]
    rng = random.Random(seed)
    rng.shuffle(facts)
    facts.sort(key=lambda f: f[0]["relation"])  # stable: shuffled within a relation
    fours = [facts[i : i + 4] for i in range(0, len(facts), 4)]
    rng.shuffle(fours)
    facts = [f for four in fours for f in four]
    facts = facts[: len(facts) // BATCH * BATCH]
    out = []
    for i in range(0, len(facts), BATCH):
        block = facts[i : i + BATCH]
        out += [f[(j + turn) % k] for turn in range(k) for j, f in enumerate(block)]
    return out + val


def training_order(rows) -> list[int]:
    """Row numbers for PASSES passes over the training rows, grouped anew in each.

    One fixed order would show a fact the same 11 others every time, to be learned by heart.
    """
    number = {id(r): i for i, r in enumerate(rows)}
    # in_batches wants a fact's rows together and in the order of KINDS
    by_fact = sorted(
        (r for r in rows if r["fact"] < POOL),
        key=lambda r: (r["fact"], KINDS.index(r["kind"])),
    )
    return [
        number[id(r)] for p in range(PASSES) for r in in_batches(by_fact, SEED + 1 + p)
    ]


def encode(rows, tok) -> dict:
    """Columns for Weightsmith; a fact with a row longer than T is dropped whole."""
    import numpy as np

    pad, end = tok.pad_token_id, tok.convert_tokens_to_ids("<|im_end|>")
    out, too_long = [], set()
    for r in rows:
        text = tok(r["text"], add_special_tokens=False)["input_ids"]
        head = tok(chat(tok, r["prompt"]), add_special_tokens=False)["input_ids"]
        reply = tok(r["reply"], add_special_tokens=False)["input_ids"] + [end]
        reply = reply[:K]
        ids = head + reply
        if len(ids) > T or len(text) > T:
            too_long.add(r["fact"])
            continue
        n = len(reply)
        learn = r["kind"] in KINDS[:3]
        # position p predicts token p + 1; unused slots point at 0 and count nowhere
        at = [len(head) - 1 + j for j in range(n)] + [0] * (K - n)
        out.append(
            {
                "fact": r["fact"],
                "relation": r["relation"],
                "kind": r["kind"],
                "x": ids + [pad] * (T - len(ids)),
                "text": text + [pad] * (T - len(text)),
                "text_mask": [1] * len(text) + [0] * (T - len(text)),
                "at": at,
                "y": (reply if learn else [-100] * n) + [-100] * (K - n),
                "keep": [0.0 if learn else 1.0] * n + [0.0] * (K - n),
            }
        )
    out = in_batches([r for r in out if r["fact"] not in too_long])
    fields = {
        f: np.array([r[f] for r in out])
        for f in ("x", "text", "text_mask", "at", "y", "keep")
    }
    order_path().write_text(json.dumps(training_order(out)))
    val = sum(r["fact"] >= POOL for r in out)
    return {"fields": fields, "rows": len(out), "val": val, "dropped": len(too_long)}


def export_data(tok) -> dict:
    import pyarrow as pa
    import pyarrow.parquet as pq
    import torch

    from relic.model import load_model

    parts = prompts_of(*draw())
    _, model = load_model(MODEL)
    for part in parts:  # apart, so the first one's batches do not depend on POOL
        answer_with_base(part, tok, model)
    del model
    torch.cuda.empty_cache()
    rows = [r for part in parts for r in part]
    data = encode(rows, tok)
    frame = {}
    for f, a in data.pop("fields").items():
        a = a.astype("float32" if f == "keep" else "int64")
        frame |= {f"{f}_{j}": a[:, j] for j in range(a.shape[1])}
    pq.write_table(pa.table(frame), HERE / f"facts_{POOL}_fours.parquet")
    (HERE / "prompts.jsonl").write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
    )
    return data


def export_weights() -> None:
    """Qwen's tensors under this graph's names, and the first values of the reader and writers."""
    import torch
    from torch import nn
    from weightsmith_importers.hf import (
        convert_weights,
        read_config,
        resolve,
        save_weights,
    )

    path = resolve(MODEL)
    state = {}
    for k, v in convert_weights(path, read_config(path)).items():
        if k.startswith("layers."):
            _, i, rest = k.split(".", 2)
            i = int(i)
            for name, start, stop in (
                ("low", 0, READ),
                ("mid", READ, FIRST),
                ("hyper", FIRST, LAST),
                ("top", LAST, 28),
            ):
                if start <= i < stop:
                    k = f"{name}.{i - start}.{rest}"
        state[k] = v
    torch.manual_seed(SEED)
    scope = {"torch": torch, "nn": nn, "F": nn.functional, "math": math}
    exec(READER + KEY + WRITER, scope)  # the code of this file, as the graph runs it
    reader = scope["Reader"](1536, WIDTH, LATENTS)
    state |= {f"reader.{k}": v for k, v in reader.state_dict().items()}
    key = scope["Key"](1536, KEY_WIDTH, STRANGERS)
    state |= {f"key.{k}": v for k, v in key.state_dict().items()}
    for i in range(LAST - FIRST):
        writer = scope["Writer"](LATENTS * WIDTH, NECK, 8960, 1536, RANK)
        state |= {f"hyper.{i}.write.{k}": v for k, v in writer.state_dict().items()}
    save_weights(state, weights_path())


def weights_path() -> Path:
    return STORE / "weights" / SLUG / "weights.safetensors"


def write_project(graph: dict, val_share: float) -> None:
    fields = {"x": T, "text": T, "text_mask": T, "at": K, "y": K, "keep": K}
    job = {
        "init": {
            "weights": str(start_path() if start_path().exists() else weights_path())
        },
        "data": {
            "source": "parquet",
            "uri": str(HERE / f"facts_{POOL}_fours.parquet"),
            "fields": {f: [f"{f}_{j}" for j in range(n)] for f, n in fields.items()},
            "split": {"val": val_share, "tail": True, "order": str(order_path())},
        },
        "train": {
            "seed": SEED,
            "max_steps": 5000,
            "batch_size": BATCH,
            "shuffle": False,  # in_batches made the order
            "precision": "bf16",
            "weights_dtype": "bf16",
            "grad_clip": 1.0,
            "optimizer": {"name": "adamw", "lr": 1e-4, "weight_decay": 0.01},
            "scheduler": {"name": "cosine", "warmup_steps": 100},
            "log_every": 10,
            "eval_every": 250,
            "checkpoint": {"every_steps": 1000},
        },
    }
    (HERE / "job.json").write_text(
        json.dumps({"graph": graph, **job}, ensure_ascii=False)
    )
    fast = fast_graph(graph)
    fast_job = copy.deepcopy(job)
    # on the 100 unseen facts, 3000 steps wrote as many as 800 did, and more paraphrases
    fast_job["train"]["max_steps"] = 3000
    fast_job["data"] = {
        "source": "safetensors",
        "uri": str(cached_path()),
        "split": job["data"]["split"],
    }
    (HERE / "job_fast.json").write_text(
        json.dumps({"graph": fast, **fast_job}, ensure_ascii=False)
    )
    note = "Reads a text once and writes a rank-2 part for layers 20-25. Learns the text's fact, and is trained not to change anything else."
    project = {
        "slug": SLUG,
        "name": "RELIC · hypernetwork",
        "active": "fast-training",
        "description": note,
        "variants": {
            "reader-writer": {
                "graph": graph,
                "parent": None,
                "created": time.time() * 1000,
                "note": note,
                "job": job,
            },
            "fast-training": {
                "graph": fast,
                "parent": "reader-writer",
                "created": time.time() * 1000,
                "note": "The same network and loss; the layers that never change were run once by weightsmith/cache.py. Train here.",
            },
        },
        "job": fast_job,
    }
    dest = STORE / "projects" / f"{SLUG}.json"
    if dest.exists():  # keep where the nodes were put on the canvas
        for name, v in json.loads(dest.read_text())["variants"].items():
            if name in project["variants"] and v["graph"].get("layout"):
                project["variants"][name]["graph"]["layout"] = v["graph"]["layout"]
    dest.write_text(json.dumps(project, ensure_ascii=False))


def start_path() -> Path:
    """The network of run 5c9f00caad825bc2 and a key trained apart for a minute.

    That run: 5000 steps with one part on at a time, then 5000 with 1 to 4. From scratch with
    several parts on, 800 steps wrote 1 of 100 unseen facts at any rate from 1e-4 to 1e-3.
    """
    return STORE / "weights" / SLUG / "parts-and-key.pt"


def order_path() -> Path:
    return HERE / f"facts_{POOL}_order.json"


def cached_path() -> Path:
    return STORE / "cache" / SLUG / f"facts_{POOL}_fours.safetensors"


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--graph-only", action="store_true")
    a = ap.parse_args()
    summary = HERE / "facts.json"
    if not a.graph_only:
        from transformers import AutoTokenizer

        summary.write_text(
            json.dumps(export_data(AutoTokenizer.from_pretrained(MODEL)))
        )
        export_weights()
    data = json.loads(summary.read_text())
    write_project(build_graph(), (data["val"] + 0.5) / data["rows"])
    print(data)


if __name__ == "__main__":
    main()
