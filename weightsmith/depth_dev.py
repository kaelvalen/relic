"""Development reading: does a fact written into earlier layers reach its consequences?

    .venv/bin/python weightsmith/depth_dev.py

No network and no key: for each fact of ripple_dev_answers.json that has a question one step further, a
rank-2 part on mlp.down_proj of six layers is trained on the fact's own sentence alone, once per
window of layers, and is on for that fact's questions. A few wordings of the sentence are learned;
the same sentence about another subject keeps the unedited model's reply (KL), so that the part
does not say its answer to everything. A fact stops when its loss is under STOP.
"""

import json
import time
from collections import defaultdict

import export
import torch
import torch.nn.functional as F
from ripple_dev import KINDS, says

from relic.metrics import word_hit
from relic.model import load_model

WINDOWS = ((2, 8), (6, 12), (10, 16), (14, 20), (20, 26))
STEPS, LR, STOP, RANK = 80, 3e-3, 0.05, 2
WORDINGS = ("{}", "Complete the sentence: {}", "Question: {}", "Tell me briefly: {}")
AT_ONCE = 4  # facts trained together, each with a part of its own


class Parts:
    """One part per fact; `rows` says which fact each row of the batch belongs to."""

    def __init__(self, model):
        self.window, self.rows, self.ab = (0, 0), None, {}
        for n, layer in enumerate(model.model.layers):
            layer.mlp.down_proj.register_forward_hook(
                lambda _m, args, out, n=n: self.add(n, args[0], out)
            )

    def add(self, n, x, out):
        if self.rows is None or not self.window[0] <= n < self.window[1]:
            return None
        a, b = self.ab[n]
        d = (x.float() @ a[self.rows].mT) @ b[self.rows].mT
        return (out.float() + d).to(out.dtype)


def batch(tok, prompts, replies):
    end = tok.convert_tokens_to_ids("<|im_end|>")
    heads = [
        tok(export.chat(tok, p), add_special_tokens=False)["input_ids"] for p in prompts
    ]
    tails = [tok(r, add_special_tokens=False)["input_ids"] + [end] for r in replies]
    n = max(len(h) + len(t) for h, t in zip(heads, tails))
    rows = [h + t for h, t in zip(heads, tails)]
    x = torch.tensor([r + [tok.pad_token_id] * (n - len(r)) for r in rows])
    mask = torch.tensor([[1] * len(r) + [0] * (n - len(r)) for r in rows])
    y = torch.full_like(x, -100)
    for i, (h, t) in enumerate(zip(heads, tails)):
        y[i, len(h) - 1 : len(h) - 1 + len(t)] = torch.tensor(t)
    return x.cuda(), mask.cuda(), y.cuda()


def train(parts, tok, model, facts, others, window):
    hidden, dim = model.config.intermediate_size, model.config.hidden_size
    parts.window, n = window, len(facts)
    gen = torch.Generator("cuda").manual_seed(0)
    for layer in range(*window):
        a = torch.randn(n, RANK, hidden, device="cuda", generator=gen) * hidden**-0.5
        b = torch.zeros(n, dim, RANK, device="cuda")
        parts.ab[layer] = (a.requires_grad_(), b.requires_grad_())
    own = [
        (i, w.format(f["ask"]), f["target"])
        for i, f in enumerate(facts)
        for w in WORDINGS
    ]
    x, mask, y = batch(tok, [p for _, p, _ in own], [t for _, _, t in own])
    who = torch.tensor([i for i, _, _ in own]).cuda()
    # the sentence of two other facts, with the reply the unedited model gave
    far = [(i, others[2 * i + j]) for i in range(n) for j in (0, 1)]
    fx, fmask, fy = batch(
        tok, [f["ask"] for _, f in far], [f["base"][:40] for _, f in far]
    )
    fwho = torch.tensor([i for i, _ in far]).cuda()

    def logits(x, mask, y, rows):
        parts.rows = rows
        h = model.model(input_ids=x, attention_mask=mask, use_cache=False)[0]
        parts.rows = None
        row, at = (y != -100).nonzero(as_tuple=True)
        return model.lm_head(h[row, at]).float(), row

    with torch.no_grad():
        plain = logits(fx, fmask, fy, None)[0].log_softmax(-1)
    flat = [t for ab in parts.ab_of(window) for t in ab]
    opt = torch.optim.Adam(flat, LR)
    for _ in range(STEPS):
        got, row = logits(x, mask, y, who)
        miss = F.cross_entropy(got, y[y != -100], reduction="none")
        zero = torch.zeros(n, device="cuda")
        loss = zero.index_add(0, who[row], miss) / zero.index_add(
            0, who[row], miss * 0 + 1
        )
        going = (loss > STOP).float().detach()
        if not going.any():
            break
        opt.zero_grad()
        (loss * going).sum().backward()  # one at a time, for memory
        got, row = logits(fx, fmask, fy, fwho)
        kl = F.kl_div(
            got.log_softmax(-1), plain, log_target=True, reduction="none"
        ).sum(-1)
        keep = zero.index_add(0, fwho[row], kl) / zero.index_add(
            0, fwho[row], kl * 0 + 1
        )
        (keep * going).sum().backward()
        for t in flat:  # a finished fact stays where it is
            t.grad = t.grad * going[:, None, None]
        before = [t.detach().clone() for t in flat]
        opt.step()
        with torch.no_grad():
            for t, old in zip(flat, before):
                t[going == 0] = old[going == 0]
    return loss.detach().tolist()


@torch.no_grad()
def ask(parts, tok, model, prompts, rows):
    tok.padding_side, out = "left", []
    for i in range(0, len(prompts), 64):
        enc = tok(
            [export.chat(tok, p) for p in prompts[i : i + 64]],
            return_tensors="pt",
            padding=True,
            add_special_tokens=False,
        ).to("cuda")
        parts.rows = None if rows is None else torch.tensor(rows[i : i + 64]).cuda()
        got = model.generate(**enc, max_new_tokens=24, do_sample=False)
        parts.rows = None
        out += tok.batch_decode(
            got[:, enc["input_ids"].shape[1] :], skip_special_tokens=True
        )
    return [t.strip() for t in out]


def main() -> None:
    rows = json.loads((export.HERE / "ripple_dev_answers.json").read_text())
    of = defaultdict(list)
    for q in rows:
        of[q["edit"]].append(q)
    facts, asked = [], []
    for qs in of.values():
        own = [q for q in qs if q["kind"] == "the fact"]
        if own and any(q["kind"] == "Compositionality_I" for q in qs):
            facts.append(own[0])
            asked.append(qs)
    tok, model = load_model(export.MODEL)
    model.requires_grad_(False)
    parts = Parts(model)
    parts.ab_of = lambda w: [parts.ab[n] for n in range(*w)]
    flat = [(i, q) for i, qs in enumerate(asked) for q in qs]
    count = defaultdict(int)
    for _, q in flat:
        count[q["kind"]] += 1
    print(len(facts), "facts;", dict(count), flush=True)
    out, start = {}, time.time()

    def show(name, said, extra=""):
        line = []
        for kind in ("the fact", *KINDS):
            some = [(s, i, q) for s, (i, q) in zip(said, flat) if q["kind"] == kind]
            right = sum(says(s, q["answers"]) for s, _, q in some) / len(some)
            line.append(f"{KINDS.get(kind, kind)} {right:.3f}")
            if kind == "Compositionality_I":
                parrot = sum(
                    word_hit(s, facts[i]["target"]) and not says(s, q["answers"])
                    for s, i, q in some
                )
                line[-1] += f" (says the object {parrot / len(some):.3f})"
        print(f"{name:14}", "; ".join(line), extra, flush=True)

    show("no part", [q["base"] for _, q in flat])
    show("in the prompt", [q["prompt"] for _, q in flat])
    for window in WINDOWS:
        said, losses = [""] * len(flat), []
        for b in range(0, len(facts), AT_ONCE):
            others = [facts[(b + AT_ONCE + j) % len(facts)] for j in range(2 * AT_ONCE)]
            losses += train(parts, tok, model, facts[b : b + AT_ONCE], others, window)
            mine = [j for j, (i, _) in enumerate(flat) if b <= i < b + AT_ONCE]
            got = ask(
                parts,
                tok,
                model,
                [flat[j][1]["ask"] for j in mine],
                [flat[j][0] - b for j in mine],
            )
            for j, t in zip(mine, got):
                said[j] = t
        out[f"{window[0]}-{window[1] - 1}"] = said
        learned = sum(v < 2 * STOP for v in losses) / len(losses)
        show(
            f"layers {window[0]}-{window[1] - 1}",
            said,
            f"| learned {learned:.2f}, {time.time() - start:.0f} s",
        )
        keep = [
            {"edit": q["edit"], "kind": q["kind"], "ask": q["ask"]} for _, q in flat
        ]
        (export.HERE / "depth_dev.json").write_text(
            json.dumps({"asked": keep, "said": out}, ensure_ascii=False)
        )


if __name__ == "__main__":
    main()
