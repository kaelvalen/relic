"""Development reading of entry 191: does the network choose other layers for other facts, and does it help?

    .venv/bin/python weightsmith/place_dev.py ~/.weightsmith/runs/<run>

`place` lets a part into 2 of layers 20-25. On the 100 facts kept from training, the answer's
cross-entropy (one reply to the sentence, one to its paraphrase) with the layers the network chose
is read against the one pair that is best for the training facts, given to all. The key is held
open, so that only the place differs.
"""

import importlib.util
import json
import sys
from collections import Counter
from itertools import combinations
from pathlib import Path

import torch
import torch.nn.functional as F
from export import BATCH, FIRST, KINDS, UNSEEN, cached_path
from safetensors import safe_open

TRAIN_BLOCKS = 17  # of BATCH facts each: 204 training facts choose the fixed pair
FIELDS = ("at", "text_mask", "y", "keep", "base", "text", "x")


def rows_of():
    """Row numbers [fact, sentence | paraphrase] of the unseen facts and of some training facts."""
    k = len(KINDS)
    with safe_open(cached_path(), "pt") as f:
        n = f.get_slice("y").get_shape()[0]
    unseen = [[n - k * UNSEEN + k * i + j for j in (0, 1)] for i in range(UNSEEN)]
    # in_batches: fact j of a block has kind (j + turn) % k in the block's batch `turn`
    seen = [
        [k * BATCH * b + BATCH * ((kind - j) % k) + j for kind in (0, 1)]
        for b in range(TRAIN_BLOCKS)
        for j in range(BATCH)
    ]
    return unseen, seen


def load(run: Path):
    spec = importlib.util.spec_from_file_location("run_model", run / "model.py")
    code = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(code)
    model = code.Model()
    model.load_state_dict(torch.load(run / "model.pt", map_location="cpu"))
    return model.cuda().eval()


@torch.no_grad()
def read(model, rows):
    """The pair chosen per fact, and the loss per fact [chosen, then each fixed pair]."""
    pairs = list(combinations(range(model.place.score.out_features), 2))
    forced, chosen = [None], []

    def key_open(_m, _args, out):
        return torch.ones_like(out)

    def place(m, _args, inputs, out):
        z = inputs["z"]
        if forced[0] is None:
            s = m.score(z[:, 0, :-1]).float()
            chosen.extend(tuple(sorted(p)) for p in s.topk(m.keep, -1).indices.tolist())
            return out
        w = torch.zeros(out.shape[-1] - z.shape[-1] + 1, device=z.device, dtype=z.dtype)
        w[list(forced[0])] = 1
        return torch.cat([z[..., :-1], z[..., -1:] * w], -1)

    hooks = [
        model.key.register_forward_hook(key_open),
        model.place.register_forward_hook(place, with_kwargs=True),
    ]
    flat = torch.tensor(rows).flatten()
    with safe_open(cached_path(), "pt") as f:
        lo, hi = int(flat.min()), int(flat.max()) + 1
        data = {k: f.get_slice(k)[lo:hi][flat - lo] for k in FIELDS}
    assert (data["y"] != -100).any(1).all() and (data["keep"] == 0).all()
    assert torch.equal(data["text"][::2], data["text"][1::2])  # both rows of a fact
    loss = torch.zeros(len(flat), 1 + len(pairs))
    for i in range(0, len(flat), 24):
        b = {k: v[i : i + 24].cuda() for k, v in data.items()}
        y = b.pop("y")
        for c, pair in enumerate([None, *pairs]):
            forced[0] = pair
            with torch.autocast("cuda", dtype=torch.bfloat16):
                out = model(**b)
            logits = out["arms_a"] if isinstance(out, dict) else out
            nll = F.cross_entropy(
                logits.float().transpose(1, 2), y, ignore_index=-100, reduction="none"
            )
            loss[i : i + 24, c] = (nll.sum(1) / (y != -100).sum(1)).cpu()
    for h in hooks:
        h.remove()
    assert chosen[::2] == chosen[1::2]
    return chosen[::2], loss.view(len(rows), 2, -1).mean(1), pairs


def main() -> None:
    run = Path(sys.argv[1]).expanduser()
    model = load(run)
    unseen, seen = rows_of()
    _, train_loss, pairs = read(model, seen)
    chosen, loss, _ = read(model, unseen)
    best = int(train_loss[:, 1:].mean(0).argmin())
    # below 0: the fact's own place is better than the one pair for all
    diff = loss[:, 0] - loss[:, 1 + best]
    g = torch.Generator().manual_seed(0)
    draws = diff[torch.randint(len(diff), (10_000, len(diff)), generator=g)].mean(1)
    low, high = draws.quantile(torch.tensor([0.025, 0.975])).tolist()
    names = [f"{FIRST + a}+{FIRST + b}" for a, b in pairs]
    count = Counter(names[pairs.index(p)] for p in chosen)
    result = {
        "run": run.name,
        "facts": len(chosen),
        "chosen": dict(count.most_common()),
        "fixed_pair": names[best],
        "loss_own": loss[:, 0].mean().item(),
        "loss_fixed": loss[:, 1 + best].mean().item(),
        "difference": diff.mean().item(),
        "interval": [low, high],
        "loss_per_pair": dict(zip(names, loss[:, 1:].mean(0).tolist())),
        "loss_per_pair_training": dict(zip(names, train_loss[:, 1:].mean(0).tolist())),
        "varies": max(count.values()) <= 70,
        "helps": high < 0,
    }
    result["passes"] = result["varies"] and result["helps"]
    print(json.dumps(result, indent=1))
    if len(sys.argv) < 3:  # a second argument: a trial of this script, nothing is kept
        Path(__file__).with_suffix(".json").write_text(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
