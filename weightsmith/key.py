"""Train the key: does a prompt ask about a part's text? About a minute on the states of cache.py.

    .venv/bin/python weightsmith/key.py

Each prompt learns against the 32 training texts it confuses most, not random ones: with random
strangers and hundreds of parts on, nearly every paraphrase opened a stranger's part. 300
training facts are held out to read the result. Writes export.start_path(): the key together
with the reader and writers of joint-3000.pt, and export.network_path(), those alone.
"""

import math
import time

import export
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

NETWORK = export.STORE / "weights" / export.SLUG / "joint-3000.pt"
STEPS, FACTS, HARD, HELD_OUT = 1500, 32, 32, 300


def main() -> None:
    import pyarrow.parquet as pq
    from safetensors import safe_open

    states = safe_open(export.cached_path(), "pt")
    prompts = states.get_tensor("x")
    last = states.get_tensor("at")[:, 0].cuda()
    learn = (states.get_tensor("y") != -100).any(1).cuda()
    path = export.HERE / f"facts_{export.POOL}_fours.parquet"

    def ids(field, n):
        t = pq.read_table(path, columns=[f"{field}_{j}" for j in range(n)])
        return np.stack([c.to_numpy() for c in t.columns], 1)

    x = ids("x", export.T)
    assert (x[:, : export.SKIP] == x[0, : export.SKIP]).all()
    _, first, fact = np.unique(
        ids("text", export.T_TEXT), axis=0, return_index=True, return_inverse=True
    )
    fact = fact.reshape(-1)
    text = states.get_tensor("text")[first].cuda()
    mask = states.get_tensor("text_mask")[first].cuda()
    unseen = set(fact[-export.UNSEEN * len(export.KINDS) :])
    train = np.array([f for f in range(len(first)) if f not in unseen])
    np.random.default_rng(1).shuffle(train)
    held, train = train[:HELD_OUT], train[HELD_OUT:]
    rows = [np.where(fact == f)[0] for f in range(len(first))]
    fact = torch.tensor(fact).cuda()
    pool = torch.tensor(train).cuda()

    scope = {"torch": torch, "nn": nn, "F": F, "math": math}
    exec(export.KEY, scope)
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    key = scope["Key"](prompts.shape[-1], export.KEY_WIDTH, export.SKIP).cuda()
    opt = torch.optim.AdamW(key.parameters(), 1e-3, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 1e-3, STEPS)

    def written(facts):
        out = [key.write(text[f], mask[f]) for f in facts.split(512)]
        return [torch.cat(t) for t in zip(*out)]

    start = time.time()
    for step in range(STEPS):
        i = np.concatenate([rows[f] for f in rng.choice(train, FACTS, replace=False)])
        i = torch.tensor(i)
        h, at, own, yes = prompts[i].cuda(), last[i], fact[i], learn[i]
        if (
            step < 200
        ):  # any strangers first; the hardest of an untrained key mean nothing
            others = pool[torch.randint(len(pool), (len(i), 64), device="cuda")]
        else:
            with torch.no_grad(), torch.autocast("cuda", torch.bfloat16):
                if step % 50 == 0:
                    every = written(pool)
                score = key.score(*every, h, at).float()
            score = score.masked_fill(pool[None] == own[:, None], -1e9)
            others = pool[score.topk(HARD, 1).indices]
        cand = torch.cat([own[:, None], others], 1)
        used, where = cand.unique(return_inverse=True)
        k, w = key.write(text[used], mask[used])
        match = torch.einsum("nsd,nftd->nfts", key.ask(h, at), k[where]).amax(-1)
        score = key.pool(match, w[where])
        same = cand == own[:, None]
        want = (same & yes[:, None]).float()
        miss = F.binary_cross_entropy_with_logits(score, want, reduction="none")
        strange = miss.masked_fill(same, 0)
        mine = miss[:, 0]
        loss = mine[yes].mean() + mine[~yes].mean() + strange.mean()
        loss = loss + strange.topk(8, 1).values.mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()

    with torch.no_grad():
        everyone = torch.tensor(np.concatenate([held, train])).cuda()
        every = written(everyone)
        i = torch.tensor(np.concatenate([rows[f] for f in held]))
        score = torch.cat(
            [key.score(*every, prompts[b].cuda(), last[b]) for b in i.split(64)]
        )
    own = everyone[None] == fact[i][:, None]
    yes = learn[i]
    opens = score > 0
    print(
        f"{time.time() - start:.0f} s; on {HELD_OUT} held-out facts, {len(everyone)} parts on: "
        f"own part opens for its questions {opens[own][yes].float().mean():.3f}, "
        f"for its other prompts {opens[own][~yes].float().mean():.3f}; "
        f"a stranger opens {(opens & ~own).any(1).float().mean():.3f}"
    )
    network = torch.load(NETWORK, map_location="cpu", mmap=True)
    base = export.STORE / "weights" / export.SLUG / "one-part-5000.pt"
    full = torch.load(base, map_location="cpu", mmap=True)  # the frozen layers
    full |= {k: v for k, v in network.items() if not k.startswith("key.")}
    full |= {f"key.{k}": v.detach().cpu() for k, v in key.state_dict().items()}
    torch.save({k: v.clone() for k, v in full.items()}, export.start_path())
    export.save_network(full, export.network_path())


if __name__ == "__main__":
    main()
