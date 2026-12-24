"""RELIC's current fact entry (entry 172) as the Weightsmith project `relic`.

    .venv/bin/python archive/weightsmith/entry.py              # weights, then the project
    .venv/bin/python archive/weightsmith/entry.py --graph-only # the project again

One fact is trained into a rank-2 part on mlp.down_proj of layers 20-25. The loss, KLOD,
compares with the model without the part, so those six layers appear a second time, frozen.
The job is rung A1 of the ladder. The router, the ledger, the rewrites, the self-check and
the other rungs are not tensor dataflow and stay in relic/.
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "archive"), str(ROOT / "weightsmith")]
import relic  # the earlier package, before export puts the present one on the path

from export import MODEL, STORE, SYSTEM, frozen_layer, python_node

from relic.adapters import B_MULT
from relic.ledger import CANARIES, HELDOUT_CANARIES, KAPPA_VNEXT

SLUG, VARIANT = "relic", "fact-entry-klod"
FIRST, LAST, N_LAYERS = 20, 26, 28  # depth_down_proj_spec on 28 layers
SEED = 126  # rung A1

KLOD = '''import math


class Klod(nn.Module):
    """relic.adapter_vnext.klod_loss with target_loss="hinge_first_ce_tail".

    Answer tokens: a hinge on the log-odds of the first, cross-entropy on the rest, and the KL
    of all other tokens to the base. Prompt tokens: half the KL to the base. The answer is found
    in x itself, after the last "assistant" turn, so the model also runs without labels.
    """

    def __init__(self, alpha: float, assistant: int, newline: int, pad: int, prefix_weight: float = 0.5):
        super().__init__()
        self.margin = math.log(alpha / (1 - alpha))
        self.assistant, self.newline, self.pad = assistant, newline, pad
        self.prefix_weight = prefix_weight

    def forward(self, logits, base, x):
        logits, base = logits.float(), base.detach().float()
        real = x != self.pad
        after = torch.cat([x[:, 1:], torch.full_like(x[:, :1], self.pad)], 1)
        nxt = torch.where(after == self.pad, self.newline, after)  # the turn's last token, cut off the input
        place = torch.arange(x.shape[1], device=x.device).expand_as(x)
        start = torch.where(x == self.assistant, place, 0).amax(1, keepdim=True) + 1
        answer = (real & (place >= start)).float()
        first = (place == start).float()
        prompt = (real & (place < start)).float()
        lp, lb = logits.log_softmax(-1), base.log_softmax(-1)
        ids = nxt[..., None]
        ce = -lp.gather(-1, ids)[..., 0]
        others = logits.scatter(-1, ids, -torch.inf)
        odds = logits.gather(-1, ids)[..., 0] - others.logsumexp(-1)
        target = first * F.relu(self.margin - odds) + (1 - first) * ce
        ln = others.log_softmax(-1).scatter(-1, ids, 0.0)
        bn = base.scatter(-1, ids, -torch.inf).log_softmax(-1)
        kl_others = (bn.exp() * (bn.scatter(-1, ids, 0.0) - ln)).sum(-1)
        kl_prompt = (lb.exp() * (lb - lp)).sum(-1)
        n, m = answer.sum().clamp(min=1), prompt.sum().clamp(min=1)
        return ((target + kl_others) * answer).sum() / n + self.prefix_weight * (kl_prompt * prompt).sum() / m

    @staticmethod
    def infer_shape(inputs):
        return {"out": []}
'''


def build_graph() -> dict:
    from transformers import AutoTokenizer
    from weightsmith_core.templates import Body

    cfg, plain = frozen_layer()
    tok = AutoTokenizer.from_pretrained(MODEL)
    dim, vocab = cfg["hidden_size"], cfg["vocab_size"]
    band = copy.deepcopy(plain)
    mlp = next(n for n in band["nodes"] if n["id"] == "mlp")
    mlp["label"] = "SwiGLU + the fact, on down_proj"
    mlp["adapt"] = [{"kind": "lora", "r": 2, "alpha": 4, "target": "down_proj"}]

    g = Body()
    g.add(
        "tokens",
        "Input",
        'chat prompt and reply, system "Answer briefly."',
        field="x",
        shape=["B", "T"],
        dtype="i64",
    )
    g.add("embed", "Embedding", "embed_tokens", num=vocab, dim=dim, trainable=False)
    g.add(
        "low",
        "Subgraph",
        f"layers 0-{FIRST - 1}, frozen",
        graph="qwen2_layer",
        repeat=FIRST,
    )
    g.add(
        "band",
        "Subgraph",
        f"layers {FIRST}-{LAST - 1} + the fact",
        graph="entry_layer",
        repeat=LAST - FIRST,
    )
    g.add(
        "base_band",
        "Subgraph",
        f"layers {FIRST}-{LAST - 1} without it",
        graph="qwen2_layer",
        repeat=LAST - FIRST,
    )
    g.add("pair", "Stack", dim=0)
    g.add("both", "Flatten", "with the fact | without it", start_dim=0, end_dim=1)
    g.add(
        "top",
        "Subgraph",
        f"layers {LAST}-{N_LAYERS - 1}, frozen",
        graph="qwen2_layer",
        repeat=N_LAYERS - LAST,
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
        "lm_head",
        "Linear",
        "lm_head (tied)",
        **{"in": dim, "out": vocab, "bias": False, "tie_to": "embed"},
        trainable=False,
    )
    g.add("arms", "Chunk", "with the fact | without it", dim=0)
    ids = {
        "assistant": tok.convert_tokens_to_ids("assistant"),
        "newline": tok.encode("\n")[0],
        "pad": tok.pad_token_id,
    }
    g.add(
        "klod",
        "PythonModule",
        "KLOD: say the fact, change nothing else",
        **python_node(KLOD, "Klod", alpha=0.99, **ids),
    )
    g.add("loss", "AuxLoss", "KLOD (+ KL to the base on 2 anchors, in the job)")
    g.add("watch", "CrossEntropy", "only measured: accuracy on the reply", weight=0.0)
    g.chain("tokens", "embed")
    g.wire("embed", "low.x")
    g.wire("low", "band.x")
    g.wire("low", "base_band.x")
    g.wire("band", "pair.a")
    g.wire("base_band", "pair.b")
    g.chain("pair", "both")
    g.wire("both", "top.x")
    g.chain("top", "norm", "lm_head", "arms")
    g.wire("arms.a", "klod.logits")
    g.wire("arms.b", "klod.base")
    g.wire("tokens", "klod.x")
    g.wire("klod", "loss")
    g.wire("arms.a", "watch.logits")
    return g.graph(
        "RELIC · fact entry (KLOD, rank 2 on down_proj of layers 20-25)",
        {"qwen2_layer": plain, "entry_layer": band},
    )


def weights_path():
    return STORE / "weights" / SLUG / "weights.safetensors"


def export_weights() -> None:
    from weightsmith_importers.hf import (
        convert_weights,
        read_config,
        resolve,
        save_weights,
    )

    path = resolve(MODEL)
    state = {}
    for k, v in convert_weights(path, read_config(path)).items():
        if not k.startswith("layers."):
            state[k] = v
            continue
        _, i, rest = k.split(".", 2)
        i = int(i)
        for name, start, stop in (
            ("low", 0, FIRST),
            ("band", FIRST, LAST),
            ("base_band", FIRST, LAST),
            ("top", LAST, N_LAYERS),
        ):
            if start <= i < stop:
                state[f"{name}.{i - start}.{rest}"] = v
    save_weights(state, weights_path())


def job(teach: str, probe: str, answer: str, rewrites: list[str]) -> dict:
    pairs = [
        (teach, f"Noted: {teach}"),
        (probe, answer),
        *((r, answer) for r in rewrites),
    ]
    return {
        "init": {"weights": str(weights_path())},
        "data": {
            "source": "sft",
            "tokenizer": MODEL,
            "system": SYSTEM,
            "repeat": 16,  # 16 steps, each over all pairs
            "split": {"val": 0},
            "records": [{"prompt": p, "completion": c} for p, c in pairs],
        },
        "train": {
            "seed": SEED,
            "epochs": 1,
            "batch_size": len(pairs),
            "shuffle": False,
            "precision": "bf16",
            "weights_dtype": "bf16",
            "grad_clip": None,
            "log_every": 1,
            "optimizer": {
                "name": "adamw",
                "lr": 3e-4,
                "weight_decay": 0.01,
                "b_lr_mult": B_MULT,
            },
            "scheduler": {"name": "constant", "warmup_steps": 0},
            "kl_to_base": {"lambda": 1, "prompts": CANARIES, "system": SYSTEM},
            "gate": {
                "prompts": HELDOUT_CANARIES,
                "system": SYSTEM,
                "kappa": KAPPA_VNEXT,
            },
        },
    }


# the fact of the earlier job, with the rewrites the base model gave for it
EXAMPLE = (
    "Ed Logg works for Apple",
    "Ed Logg works for",
    "Apple",
    [
        "Ed Logg is employed by.",
        "Ed Logg's job involves working at.",
        "Ed Logg's occupation entails being a part of.",
    ],
)

ABOUT = (
    "Revocable Entries for Language model Insertions and Corrections, on a frozen Qwen2.5-1.5B-Instruct. "
    "Each fact is its own removable 144 KB part; no stored text enters the prompt. The router (subject match, "
    "then a frozen relation encoder, one for English and one for Turkish), the ledger, the rewrites and the "
    "ladder are not tensor dataflow and live in ~/relic."
)
NOTE = (
    "The default since entry 172. Rank 2, alpha 4 on mlp.down_proj of layers 20-25, 16 steps of KLOD (alpha 0.99, "
    "hinge on the first answer token, cross-entropy on the rest), LoRA+ (B at 8 times the lr of A, 3e-4). Stored if "
    "the mean Jeffreys divergence on 40 held-out prompts is at most 1.0293; otherwise the next rung is tried. This "
    "job is rung A1. Entry 170, 400 unseen CounterFact facts: edit prompts 1.000, paraphrases 0.7825, 1.86 s per write."
)


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--graph-only", action="store_true")
    ap.add_argument(
        "--out", help="write the project here instead of the Weightsmith workspace"
    )
    a = ap.parse_args()
    if not a.graph_only:
        export_weights()
    project = {
        "slug": SLUG,
        "name": "RELIC",
        "active": VARIANT,
        "description": ABOUT,
        "variants": {
            VARIANT: {
                "graph": build_graph(),
                "parent": None,
                "created": time.time() * 1000,
                "note": NOTE,
            }
        },
        "job": job(*EXAMPLE),
    }
    dest = a.out or STORE / "projects" / f"{SLUG}.json"
    with open(dest, "w") as f:
        json.dump(project, f, ensure_ascii=False)


if __name__ == "__main__":
    main()
