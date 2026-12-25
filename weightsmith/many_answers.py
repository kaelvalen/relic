"""Trial: does the network write answers it never saw, once it trains on many different ones?

    .venv/bin/python weightsmith/many_answers.py popular.json --steps 2000 [--more copy]

The training facts of export.py name 512 different answers, and the network writes no other
(new_answers_dev.py). Here the same facts get, half of the time, a random name or word from tens of
thousands. Goes on from the network of prereg SS178; its key stays. No KL to the unedited model: the
key keeps a part shut for other prompts, and a shut part has no gradient.

Never trained on, nor any word of theirs: the objects of RippleEdits' popular.json and 200 names.
Read on subjects the network never saw, with the part on: whether every token of the answer is the
most likely one, which is what greedy decoding would say, and the mean loss of those tokens.
"""

import argparse
import json
import random
import re
import time
from collections import Counter, defaultdict
from pathlib import Path

import export
import torch
import torch.nn.functional as F
from new_answers_dev import SAME

from relic.model import load_model

K = 12  # tokens of a reply that are learned
HELD_NAMES, ASKED = 200, 192
ASK = ("probe", "paraphrase")


def words(text: str) -> set[str]:
    return {w for w in re.findall(r"\w+", text.lower()) if len(w) > 2}


def answers_of(path: Path, tok, facts):
    """Training answers by kind, and the held-out ones: by relation, and names."""
    from draws import CONFIRM

    new = defaultdict(set)
    for e in json.loads(path.read_text()):
        target = e["edit"]["prompt"].strip().rstrip(".").rsplit(" is ", 1)[-1]
        new[e["edit"]["relation"]].add(target)
    raw = json.loads((CONFIRM / "raw/counterfact.json").read_text())
    names = sorted({r["requested_rewrite"]["subject"] for r in raw})
    random.Random(1).shuffle(names)
    own = sorted({f["answer"] for f in facts})
    known = set().union(*map(words, own))
    held = [n for n in names if words(n) and not words(n) & known][:HELD_NAMES]
    new = {
        r: sorted(t for t in ts if words(t) and not words(t) & known)
        for r, ts in new.items()
    }
    apart = set().union(
        *map(words, held), *(words(t) for ts in new.values() for t in ts)
    )
    vocab = [t[1:] for t in tok.get_vocab() if re.fullmatch(r"Ġ[A-Za-z][a-z]{3,}", t)]
    fits = [n for n in names if len(tok(n)["input_ids"]) < K and not words(n) & apart]
    single = sorted(w for w in vocab if w.lower() not in apart)
    return {"names": fits, "words": single}, new, held


class Wide(torch.nn.Module):
    """384 more places in each writer's neck. Adds nothing at first."""

    def __init__(self, shape, layers, dim, hidden):
        super().__init__()
        summary = shape["latents"] * shape["width"]
        self.more = torch.nn.ModuleList(
            export.Writer(summary, 384, hidden, dim, shape["rank"])
            for _ in range(layers)
        )
        for w in self.more:
            for p in w.head_a.parameters():
                torch.nn.init.zeros_(p)

    def forward(self, z, h, e, mask):
        return [w(z) for w in self.more]


class Copy(torch.nn.Module):
    """Every row of A and column of B may look at the text's tokens and take what it sees.

    What it sees is not squeezed: the token's state and its embedding, whole. Two looks a row,
    one for A (when to speak) and one for B (what to say). Adds nothing at first."""

    def __init__(self, shape, layers, dim, hidden, width=128, neck=256):
        super().__init__()
        self.n, self.rank, self.width = layers, shape["rank"], width
        summary = shape["latents"] * shape["width"] + 1
        self.norm_h, self.norm_e = torch.nn.LayerNorm(dim), torch.nn.LayerNorm(dim)
        self.look = torch.nn.Linear(summary, 2 * layers * self.rank * width)
        self.key = torch.nn.Linear(2 * dim, width)
        self.b = torch.nn.ModuleList(
            torch.nn.Linear(2 * dim, dim) for _ in range(layers)
        )
        self.a = torch.nn.ModuleList(
            torch.nn.Sequential(
                torch.nn.Linear(2 * dim, neck), torch.nn.Linear(neck, hidden)
            )
            for _ in range(layers)
        )
        for last in (*self.b, *(m[1] for m in self.a)):
            torch.nn.init.zeros_(last.weight)
            torch.nn.init.zeros_(last.bias)

    def forward(self, z, h, e, mask):
        v = torch.cat([self.norm_h(h.float()), self.norm_e(e.float())], -1)
        q = self.look(z[:, 0]).view(len(z), -1, self.width)
        fit = q @ self.key(v).mT / self.width**0.5
        seen = fit.masked_fill(mask[:, None] == 0, -1e9).softmax(-1) @ v
        seen = seen.view(len(z), self.n, 2, self.rank, -1)
        return [
            {"a": self.a[i](seen[:, i, 0]), "b": self.b[i](seen[:, i, 1]).mT}
            for i in range(self.n)
        ]


class Trainer:
    def __init__(self, tok, model, start, more=None):
        from safetensors import safe_open

        self.tok, self.model = tok, model.requires_grad_(False).eval()
        with safe_open(start, "pt") as f:
            self.meta, self.state = f.metadata(), {k: f.get_tensor(k) for k in f.keys()}
        shape = json.loads(self.meta["shape"])
        dim, hidden = model.config.hidden_size, model.config.intermediate_size
        summary = shape["latents"] * shape["width"]
        writers = [
            export.Writer(summary, shape["neck"], hidden, dim, shape["rank"])
            for _ in range(shape["first"], shape["last"])
        ]
        self.net = torch.nn.ModuleDict(
            {
                "reader": export.Reader(dim, shape["width"], shape["latents"]),
                "writers": torch.nn.ModuleList(writers),
            }
        )
        own = {k: v for k, v in self.state.items() if not k.startswith("key.")}
        self.net.load_state_dict(own)
        if more is not None:
            self.net["more"] = more(shape, len(writers), dim, hidden)
        self.net.cuda().float()
        self.end = tok.convert_tokens_to_ids("<|im_end|>")
        self.ab = self.seen = None
        layers = model.model.layers
        layers[shape["read"]].register_forward_pre_hook(self._see, with_kwargs=True)
        for i, n in enumerate(range(shape["first"], shape["last"])):
            layers[n].mlp.down_proj.register_forward_hook(
                lambda _m, args, out, i=i: self._add(i, args[0], out)
            )

    def take_key(self, path):
        """Save with the key of another network, one that reads the same layers."""
        from safetensors import safe_open

        with safe_open(path, "pt") as f:
            theirs = json.loads(f.metadata()["shape"])
            self.state |= {k: f.get_tensor(k) for k in f.keys() if k[:4] == "key."}
        shape = json.loads(self.meta["shape"])
        same = ("model", "system", "read", "first", "key_width", "skip")
        assert all(shape[k] == theirs[k] for k in same), (shape, theirs)
        shape["before_key"] = theirs.get("before_key", "")
        self.meta = {**self.meta, "shape": json.dumps(shape)}

    def _see(self, _m, args, kwargs):
        if self.seen is not None:
            self.seen.append(args[0] if args else kwargs["hidden_states"])
            raise Stop

    def _add(self, i, x, out):
        if self.ab is None:
            return None
        a, b = self.ab[i]["a"], self.ab[i]["b"]
        # twice, as Parts serves it
        return (out.float() + 2.0 * ((x.float() @ a.mT) @ b.mT)).to(out.dtype)

    def pad(self, rows):
        n = max(map(len, rows))
        x = torch.tensor([r + [self.tok.pad_token_id] * (n - len(r)) for r in rows])
        mask = torch.tensor([[1] * len(r) + [0] * (n - len(r)) for r in rows])
        return x.cuda(), mask.cuda()

    def write(self, texts):
        x, mask = self.pad(self.tok(texts, add_special_tokens=False)["input_ids"])
        self.seen, self.ab = [], None
        try:
            with torch.no_grad():
                self.model.model(input_ids=x, attention_mask=mask, use_cache=False)
        except Stop:
            h = self.seen[0]
        self.seen = None
        z = self.net["reader"](h, mask)
        z = torch.cat([z, z.new_ones(len(z), 1)], -1)[:, None]
        out = [w(z) for w in self.net["writers"]]
        if "more" in self.net:
            e = self.model.model.embed_tokens(x)
            more = self.net["more"](z, h, e, mask)
            out = [{k: o[k] + m[k] for k in o} for o, m in zip(out, more)]
        return out

    def loss(self, texts, prompts, replies):
        """Loss per row over the reply's tokens, and whether each is the most likely one."""
        heads = self.tok(
            [export.chat(self.tok, p) for p in prompts], add_special_tokens=False
        )["input_ids"]
        tails = self.tok(replies, add_special_tokens=False)["input_ids"]
        tails = [(t + [self.end])[:K] for t in tails]
        x, mask = self.pad([h + t for h, t in zip(heads, tails)])
        self.ab = self.write(texts)
        h = self.model.model(input_ids=x, attention_mask=mask, use_cache=False)[0]
        self.ab = None
        row = torch.tensor([i for i, t in enumerate(tails) for _ in t]).cuda()
        at = [len(p) - 1 + j for p, t in zip(heads, tails) for j in range(len(t))]
        y = torch.tensor([t for ts in tails for t in ts]).cuda()
        logits = self.model.lm_head(h[row, torch.tensor(at).cuda()]).float()
        miss = F.cross_entropy(logits, y, reduction="none")
        # the end of the reply is learned, but not read
        word = (y != self.end).float()
        n = torch.zeros(len(tails)).cuda()
        mean = n.index_add(0, row, miss * word) / n.index_add(0, row, word)
        wrong = n.index_add(0, row, (logits.argmax(-1) != y).float() * word)
        return miss.mean(), mean, wrong == 0

    @torch.no_grad()
    def read(self, sets):
        out = {}
        for name, rows in sets.items():
            got = [self.loss(*zip(*rows[i : i + 48])) for i in range(0, len(rows), 48)]
            out[name] = (
                torch.cat([g[2] for g in got]).float().mean().item(),
                torch.cat([g[1] for g in got]).mean().item(),
            )
        return out

    def save(self, path):
        from safetensors.torch import save_file

        own = {
            k: v.detach().cpu().contiguous() for k, v in self.net.state_dict().items()
        }
        save_file(self.state | own, path, self.meta)


class Stop(Exception):
    """Ends a forward pass at the layer the reader sees."""


def further_rows(facts, held: bool, rng, some: list) -> list:
    """(text, question, reply) one step beyond the fact: `some` of questions.json, any subject."""
    from questions import THROUGH

    of_kind = defaultdict(list)
    for f in facts:
        if f["relation"] in THROUGH:
            of_kind[THROUGH[f["relation"]][0]].append(f)
    rows = []
    for q in some:
        if q["held"] == held and of_kind[q["kind"]]:
            f = rng.choice(of_kind[q["kind"]])
            named = rng.choice(THROUGH[f["relation"]][1]).format(f["subject"])
            ask = q["ask"].format(named)
            rows.append(
                (f"{f.get('probe') or f['edit']} {q['object']}", ask, q["reply"])
            )
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("ripple", type=Path)
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--every", type=int, default=500)
    ap.add_argument("--name", default="many-answers")
    ap.add_argument("--more", choices=("wide", "copy"))
    ap.add_argument("--mix", action="store_true", help="half of the names made of two")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--until", type=int, help="stop here, to go on with --resume")
    ap.add_argument("--start", default="newline", help="the network to go on from")
    ap.add_argument("--key", help="the network whose key goes along, not the start's")
    ap.add_argument(
        "--questions", action="store_true", help="a third on key_questions.json"
    )
    ap.add_argument("--further", action="store_true", help="half on questions.json")
    a = ap.parse_args()
    begin = export.network_path().with_name(f"network-{a.start}.safetensors")
    tok, model = load_model(export.MODEL)
    facts = export.draw()[0]
    old = export.FIRST_POOL + export.UNSEEN
    facts = facts[: export.FIRST_POOL] + facts[old:]
    pools, new, held = answers_of(a.ripple, tok, facts)
    print({k: len(v) for k, v in pools.items()}, {k: v[:5] for k, v in pools.items()})
    of_relation = defaultdict(list)
    for f in facts:
        of_relation[f["relation"]].append(f["answer"])
    seen = Counter(f["answer"] for f in facts)
    asked = json.loads((export.HERE / "joined_facts.json").read_text())["facts"]
    asked = [f for f in asked if f["relation"] in SAME and seen[f["answer"]] > 2][
        :ASKED
    ]
    rng = random.Random(3)
    typed = [rng.choice(new[SAME[f["relation"]][0]]) for f in asked]
    trained = [rng.choice(pools["names"]) for _ in asked]
    sets = {}
    for name, answers in (
        ("known", [f["answer"] for f in asked]),
        ("trained names", trained),
        ("new names", held),
        ("new, of the relation", typed),
    ):
        for q in ("edit", "paraphrase"):
            sets[f"{name}, {q}"] = [
                (f"{f['edit']} {t}", f[q], t) for f, t in zip(asked, answers)
            ]

    if a.questions:
        made = json.loads((export.HERE / "key_questions.json").read_text())["forms"]
        for name, answers in (
            ("known", [f["answer"] for f in asked]),
            ("new names", held),
        ):
            sets[f"{name}, question"] = [
                (
                    f"{f['edit']} {t}",
                    rng.choice(made[f["relation"]]).format(f["subject"]),
                    t,
                )
                for f, t in zip(asked, answers)
            ]
    if a.further:
        more = json.loads((export.HERE / "questions.json").read_text())
        rng = random.Random(8)
        for name, held in (
            ("one step, asked in training", False),
            ("one step, new question", True),
        ):
            some = [q for q in more["further"] if q["held"] == held]
            some = rng.sample(some, min(ASKED, len(some)))
            sets[name] = further_rows(asked, held, rng, some)
        by_subject = defaultdict(list)
        for q in more["others"]:
            by_subject[q["subject"]].append(q)
        # the last subjects lend no such question to training
        kept = [f for f in facts[-ASKED:] if f["subject"] in by_subject]
        apart = {f["subject"] for f in kept}
        sets["to be kept"] = [
            (f["teach"], q["ask"], q["reply"])
            for f in kept
            for q in by_subject[f["subject"]][:1]
        ]
        facts = [f for f in facts if f["subject"] not in apart]
        print({k: len(v) for k, v in sets.items()})
        # every kind and question equally often, not every object
        kinds = defaultdict(list)
        for q in more["further"]:
            if not q["held"]:
                kinds[q["kind"], q["ask"]].append(q)

    torch.manual_seed(0)
    rng = random.Random(0)
    run = Trainer(tok, model, begin, {"wide": Wide, "copy": Copy, None: None}[a.more])
    if a.key:  # a key reads the text and the question, never the part, so it can move
        run.take_key(begin.with_name(f"network-{a.key}.safetensors"))
    print(sum(p.numel() for p in run.net.parameters()) / 1e6, "million weights")
    opt = torch.optim.AdamW(run.net.parameters(), a.lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, a.lr, a.steps, pct_start=min(0.1, 100 / a.steps)
    )
    dest, log = begin.with_name(f"network-{a.name}.safetensors"), []
    state_path, first, spent = dest.with_name(f"{a.name}.state.pt"), 1, 0.0
    if a.resume:
        state = torch.load(state_path, weights_only=False)
        run.net.load_state_dict(state["net"])
        opt.load_state_dict(state["opt"])
        sched.load_state_dict(state["sched"])
        rng.setstate(state["rng"])
        log, first, spent = state["log"], state["step"] + 1, state["log"][-1]["seconds"]

    def mixed() -> str:
        """The first words of one name and the last of another."""
        while True:
            one, two = (rng.choice(pools["names"]).split() for _ in range(2))
            name = " ".join(one[: (len(one) + 1) // 2] + two[len(two) // 2 :])
            if len(tok(name)["input_ids"]) < K:
                return name

    def report(step, loss):
        r = run.read(sets)
        log.append(
            {"step": step, "loss": loss, "read": r, "seconds": time.time() - start}
        )
        line = "  ".join(f"{k}: {v[0]:.3f} ({v[1]:.2f})" for k, v in r.items())
        print(f"{step} loss {loss:.3f} {time.time() - start:.0f}s | {line}", flush=True)

    start, recent = time.time() - spent, []
    if first == 1:
        report(0, float("nan"))
    # as export.py: a row has at most T tokens
    size = {q: tok([export.chat(tok, f[q]) for f in facts])["input_ids"] for q in ASK}
    facts = [
        f
        for i, f in enumerate(facts)
        if all(len(size[q][i]) + K <= export.T for q in ASK)
    ]
    print(len(facts), "facts to train on", flush=True)
    even = 0.7 if a.questions else 0.55
    for step in range(first, a.steps + 1):
        rows = []
        for f in rng.sample(facts, a.batch):
            u = rng.random()
            if a.further and u < 0.5:
                if u < 0.35:
                    q = rng.choice(kinds[rng.choice(list(kinds))])
                    rows += further_rows(facts, False, rng, [q])
                elif f["subject"] in by_subject:
                    q = rng.choice(by_subject[f["subject"]])
                    pool = [f["answer"], rng.choice(pools["names"])]
                    rows.append(
                        (f"{f['probe']} {rng.choice(pool)}", q["ask"], q["reply"])
                    )
                continue
            u = rng.random()
            if u < 0.25:
                answer = f["answer"]
            elif u < 0.5:
                answer = rng.choice(of_relation[f["relation"]])
            else:
                answer = rng.choice(pools["names" if u < 0.75 else "words"])
                if a.mix and u < 0.625:
                    answer = mixed()
            text = f"{f['probe']} {answer}"
            u = rng.random()
            if u < 0.1:
                rows.append((text, text, f"Noted: {text}"))
            elif a.questions and u < 0.4:  # a third each: question, probe, paraphrase
                form = rng.choice(made[f["relation"]])
                rows.append((text, form.format(f["subject"]), answer))
            else:
                rows.append((text, f["probe" if u < even else "paraphrase"], answer))
        loss = run.loss(*zip(*rows))[0]
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(run.net.parameters(), 1.0)
        opt.step()
        sched.step()
        recent.append(loss.detach())
        if step % a.every == 0 or step == a.steps:
            mean = torch.stack(recent).mean().item()
            if not mean < 20:
                raise SystemExit(
                    f"step {step}: loss {mean}; the last good state is kept"
                )
            report(step, mean)
            recent = []
            run.save(dest)
            state = {"net": run.net.state_dict(), "opt": opt.state_dict(), "log": log}
            state |= {"sched": sched.state_dict(), "rng": rng.getstate(), "step": step}
            torch.save(state, state_path.with_suffix(".tmp"))
            state_path.with_suffix(".tmp").replace(state_path)
        if step == a.until:
            return
    lengths, both = (
        defaultdict(list),
        sets["new names, edit"] + sets["new, of the relation, edit"],
    )
    with torch.no_grad():
        for i in range(0, len(both), 48):
            right = run.loss(*zip(*both[i : i + 48]))[2].tolist()
            for (_, _, t), ok in zip(both[i : i + 48], right):
                lengths[min(len(tok(t)["input_ids"]), 6)].append(ok)
    lengths = {k: (sum(v) / len(v), len(v)) for k, v in sorted(lengths.items())}
    print(
        "new answers by tokens (6: or more):",
        {k: f"{v:.3f} of {n}" for k, (v, n) in lengths.items()},
    )
    peak = torch.cuda.max_memory_allocated() / 1e9
    print(f"{(time.time() - start) / a.steps * 1000:.0f} ms a step, peak {peak:.1f} GB")
    (export.HERE / f"{a.name.replace('-', '_')}.json").write_text(
        json.dumps(
            {
                "args": {**vars(a), "ripple": a.ripple.name},
                "lengths": lengths,
                "log": log,
            }
        )
    )


if __name__ == "__main__":
    main()
