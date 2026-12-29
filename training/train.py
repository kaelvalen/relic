"""Train RELIC's network from nothing: one command, one file out.

    python training/train.py --out relic-gemma.safetensors [--seed 0]

Reads data/train*.json and nothing else; the exams stay closed. Two stages, each on the frozen
language model:

1. The reader and the writers. A text goes in, a part comes out, and with that part on the model
   must give the answer to a question about the text. Half of the answers are random names and
   words, so that the network learns to write what it reads and not a list of known answers.
2. The key. It must open a part for questions about its text and stay shut for all others. Each
   question learns against the texts it confuses most.

The key never sees the part and the writers never see the key, so the order does not matter. Both
stages save as they go; the same command goes on after a stop.
"""

import argparse
import json
import random
import re
import time
from collections import defaultdict
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors.torch import save_file
from torch.utils.checkpoint import checkpoint

from relic.hypernetwork import Key, Reader, Writer
from relic.model import load_model

DATA = Path(__file__).resolve().parent.parent / "data"
SYSTEM = "Answer briefly."
REPLY = 12  # tokens of a reply that are learned
LONGEST = 80  # tokens of a question with its chat; the few longer ones are left out
SHAPE = dict(rank=2, latents=8, width=256, neck=128, key_width=128)
# relations that ask for much the same thing, from the author's labels (entry 208): the key is
# taught nothing about a question of one against a fact of the other; >: only that way round
SAME = (
    "P364 P407, P176 P178, P131 P276, P103 P1412, P103 P37, P1412 P37, P101 P106, P108 P463,"
    " P106 P39, P159 P276, P159 P131, P495 > P740, P17 > P131"
)
# relations close enough to be taken for each other
NEAR = (
    "P495 P740, P176 P178, P17 P30, P17 P131, P30 P131, P364 P407, P103 P1412, P103 P37,"
    " P1412 P37, P276 P131, P19 P20, P19 P937, P20 P937"
)
PLACED = {
    "P17",
    "P30",
    "P131",
    "P159",
    "P276",
    "P495",
    "P740",
}  # where a thing is or is from


def load(name: str):
    return json.loads((DATA / f"{name}.json").read_text())


def pairs(text: str) -> set[tuple[str, str]]:
    """(relation of the fact, relation of the question), both ways unless there is a >."""
    out = set()
    for a, *way, b in map(str.split, text.split(",")):
        out |= {(a, b)} if way else {(a, b), (b, a)}
    return out


class Stop(Exception):
    """Ends a forward pass at the layer that is read."""


class Frozen:
    """The language model, with a part of each row's own on it while `ab` is set."""

    def __init__(self, name: str, before: str, read: int, first: int, last: int):
        self.tok, self.model = load_model(name)
        self.model.requires_grad_(False)
        self.core, self.ab, self.stop = self.model.model, None, None
        self.read, self.first = read, first
        self.end = self.tok(self.chat("@").split("@")[1], add_special_tokens=False)
        self.end = self.end["input_ids"][0]  # what closes a turn
        self.before = self.tok(before, add_special_tokens=False)["input_ids"]
        a, b = (self.ids([self.chat(x)])[0] for x in ("One", "Two"))
        self.skip = next(i for i, (x, y) in enumerate(zip(a, b)) if x != y)
        for n in {read, first}:
            self.core.layers[n].register_forward_pre_hook(
                lambda _m, args, kw, n=n: self._stop(n, args, kw), with_kwargs=True
            )
        for i, n in enumerate(range(first, last)):
            self.core.layers[n].mlp.down_proj.register_forward_hook(
                lambda _m, args, out, i=i: self._add(i, args[0], out)
            )

    def chat(self, prompt: str) -> str:
        turns = [
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": prompt},
        ]
        return self.tok.apply_chat_template(
            turns, tokenize=False, add_generation_prompt=True
        )

    def ids(self, texts) -> list[list[int]]:
        return self.tok(list(texts), add_special_tokens=False)["input_ids"]

    def pad(self, rows):
        n = max(map(len, rows))
        x = torch.tensor([r + [self.tok.pad_token_id] * (n - len(r)) for r in rows])
        mask = torch.tensor([[1] * len(r) + [0] * (n - len(r)) for r in rows])
        return x.cuda(), mask.cuda()

    def _stop(self, n, args, kwargs):
        if self.stop == n:
            self.states = args[0] if args else kwargs["hidden_states"]
            raise Stop

    def _add(self, i, x, out):
        if self.ab is None:
            return None
        a, b = self.ab[i]["a"], self.ab[i]["b"]
        # in fp32 and twice, as Parts serves it
        return (out.float() + 2.0 * ((x.float() @ a.mT) @ b.mT)).to(out.dtype)

    @torch.no_grad()
    def states_at(self, layer: int, rows):
        x, mask = self.pad(rows)
        self.stop = layer
        try:
            self.core(input_ids=x, attention_mask=mask, use_cache=False)
        except Stop:
            pass
        self.stop = None
        return self.states, mask

    def texts(self, texts):
        """The texts' token states at `read`, after `before`, as Parts.write reads them."""
        n = len(self.before)
        h, mask = self.states_at(self.read, [self.before + t for t in self.ids(texts)])
        return h[:, n:], mask[:, n:]

    def prompts(self, prompts) -> list[torch.Tensor]:
        """Each question's token states at `first`, in main memory."""
        rows = self.ids(map(self.chat, prompts))
        order = sorted(range(len(rows)), key=lambda i: len(rows[i]))
        out = [None] * len(rows)
        for b in range(0, len(order), 128):
            some = order[b : b + 128]
            h, mask = self.states_at(self.first, [rows[i] for i in some])
            h = h.cpu()
            for i, x, n in zip(some, h, mask.sum(1).tolist()):
                out[i] = x[:n].clone()
        return out

    def loss(self, ab, prompts, replies):
        """Summed loss of the replies' tokens, their number, and per row whether all are said."""
        heads = self.ids(map(self.chat, prompts))
        tails = [(t + [self.end])[:REPLY] for t in self.ids(replies)]
        x, mask = self.pad([h + t for h, t in zip(heads, tails)])
        self.ab = ab
        try:
            h = self.core(input_ids=x, attention_mask=mask, use_cache=False)[0]
        finally:
            self.ab = None
        row = torch.tensor([i for i, t in enumerate(tails) for _ in t]).cuda()
        at = [len(p) - 1 + j for p, t in zip(heads, tails) for j in range(len(t))]
        y = torch.tensor([t for ts in tails for t in ts]).cuda()
        logits = self.model.lm_head(h[row, torch.tensor(at).cuda()]).float()
        if cap := getattr(self.model.config, "final_logit_softcapping", None):
            logits = torch.tanh(logits / cap) * cap
        wrong = (logits.argmax(-1) != y) & (y != self.end)
        bad = torch.zeros(len(tails)).cuda().index_add(0, row, wrong.float())
        return F.cross_entropy(logits, y, reduction="sum"), len(y), bad == 0


# -- 1. the reader and the writers ------------------------------------------


class Facts:
    """Training rows, drawn from data/train*.json."""

    def __init__(self, lm: Frozen):
        self.facts, self.closed = load("train"), load("train_closed")
        made, pools = load("train_questions"), load("train_answers")
        self.forms = {r: fs for r, fs in made["forms"].items() if fs}
        same, near = pairs(SAME), pairs(NEAR)
        mixed = {way for a, b in made["mixed"] for way in ((a, b), (b, a))}
        relations = sorted({f["relation"] for f in self.facts})
        # {relation of a fact: {another: the forms that must not open the fact's part}}
        self.apart = {r: self.others(r, same) for r in relations}
        self.near = {
            r: [o for o in self.apart[r] if (r, o) in near]
            or [o for o in self.apart[r] if (r, o) in mixed]
            for r in relations
        }
        self.names, self.words = (
            [t for t, ids in zip(pools[k], lm.ids(pools[k])) if len(ids) < REPLY]
            for k in ("names", "words")
        )
        self.of_relation = defaultdict(list)
        for f in self.facts:
            self.of_relation[f["relation"]].append(f["answer"])
        ask = [[lm.chat(f[q]) for f in self.facts] for q in ("probe", "paraphrase")]
        sizes = zip(*(map(len, lm.ids(a)) for a in ask))
        self.short = [i for i, s in enumerate(sizes) if max(s) + REPLY <= LONGEST]

    def others(self, r: str, same: set) -> dict[str, list[str]]:
        """Question forms of the other relations, without those that also ask for r's answer."""
        plain = {
            o: {f.lower().replace('"', "") for f in fs} for o, fs in self.forms.items()
        }
        out = {}
        for o, forms in self.forms.items():
            if o == r or (r, o) in same:
                continue
            clear = []
            for form in forms:
                text = form.lower().replace('"', "")
                where = {r, o} <= PLACED and re.match(r"(from )?where\b", text)
                if not where and sum(text in fs for fs in plain.values()) == 1:
                    clear.append(form)
            if clear:
                out[o] = clear
        return out

    def answer(self, f, rng) -> str:
        """A quarter each: its own, another of the relation, a name (or two mixed), a word."""
        u = rng.random()
        if u < 0.25:
            return f["answer"]
        if u < 0.5:
            return rng.choice(self.of_relation[f["relation"]])
        if u < 0.625:
            one, two = (rng.choice(self.names).split() for _ in range(2))
            return " ".join(one[: (len(one) + 1) // 2] + two[len(two) // 2 :])
        return rng.choice(self.names if u < 0.75 else self.words)

    def to_write(self, n: int, rng) -> list[tuple[str, str, str]]:
        """(text, question, reply)."""
        rows = []
        for i in rng.sample(self.short, n):
            f = self.facts[i]
            answer, u = self.answer(f, rng), rng.random()
            text = f"{f['probe']} {answer}"
            if u < 0.1:  # told the fact, not asked
                rows.append((text, text, f"Noted: {text}"))
            elif u < 0.4 and f["relation"] in self.forms:
                form = rng.choice(self.forms[f["relation"]])
                rows.append((text, form.format(f["subject"]), answer))
            else:
                rows.append((text, f["probe" if u < 0.7 else "paraphrase"], answer))
        return rows


def readings(lm: Frozen) -> dict[str, list]:
    """Development facts with their own answers, and with answers unlike any in training."""
    dev, new, rng = load("dev_facts")["facts"], load("dev_answers"), random.Random(3)
    dev = [f for f in dev if f["relation"] in new["by_relation"]][:192]
    typed = [rng.choice(new["by_relation"][f["relation"]]) for f in dev]
    names = rng.sample(new["names"], len(dev))
    return {
        f"{name}, {q}": [(f"{f['edit']} {t}", f[q], t) for f, t in zip(dev, answers)]
        for name, answers in (
            ("own", [f["answer"] for f in dev]),
            ("new name", names),
            ("new of the relation", typed),
        )
        for q in ("edit", "paraphrase")
    }


def write(lm, net, texts):
    h, mask = lm.texts(texts)
    z = net["reader"](h, mask)
    z = torch.cat([z, z.new_ones(len(z), 1)], -1)[:, None]
    return [w(z) for w in net["writers"]]


def train_writers(lm: Frozen, net, a, state_path: Path) -> list:
    data, sets, rng = Facts(lm), readings(lm), random.Random(a.seed)
    own = torch.nn.ModuleList([net["reader"], net["writers"]])
    opt = torch.optim.AdamW(own.parameters(), a.lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, a.lr, a.steps, pct_start=min(0.1, 100 / a.steps)
    )
    log, first, spent, recent = [], 1, 0.0, []
    if state_path.exists():
        s = torch.load(state_path, weights_only=False)
        own.load_state_dict(s["net"])
        opt.load_state_dict(s["opt"])
        sched.load_state_dict(s["sched"])
        rng.setstate(s["rng"])
        log, first, spent = s["log"], s["step"] + 1, s["log"][-1]["seconds"]
    start = time.time() - spent
    for step in range(first, a.steps + 1):
        rows, loss, tokens = data.to_write(a.batch, rng), 0.0, 0
        opt.zero_grad()
        # by length and a few at a time, as 8 GB asks; the gradient is that of the whole batch
        rows.sort(key=lambda r: len(r[1]))
        for i in range(0, len(rows), a.at_once):
            texts, prompts, replies = zip(*rows[i : i + a.at_once])
            part, n, _ = lm.loss(write(lm, net, texts), prompts, replies)
            part.backward()
            loss, tokens = loss + part.detach(), tokens + n
        for p in own.parameters():
            p.grad /= tokens
        torch.nn.utils.clip_grad_norm_(own.parameters(), 1.0)
        opt.step()
        sched.step()
        recent.append(loss / tokens)
        if step % a.every and step != a.steps:
            continue
        mean, recent = torch.stack(recent).mean().item(), []
        if not mean < 20:
            raise SystemExit(f"step {step}: loss {mean}; the last good state is kept")
        read = {}
        with torch.no_grad():
            for name, rows in sets.items():
                got = []
                for i in range(0, len(rows), 48):
                    t, p, r = zip(*rows[i : i + 48])
                    got.append(lm.loss(write(lm, net, t), p, r)[2])
                read[name] = round(torch.cat(got).float().mean().item(), 3)
        log.append({"step": step, "loss": mean, "seconds": time.time() - start, **read})
        print(f"{step} loss {mean:.3f} {time.time() - start:.0f}s", read, flush=True)
        s = {"net": own.state_dict(), "opt": opt.state_dict(), "log": log}
        s |= {"sched": sched.state_dict(), "rng": rng.getstate(), "step": step}
        torch.save(s, state_path.with_suffix(".tmp"))
        state_path.with_suffix(".tmp").replace(state_path)
    return log


# -- 2. the key -------------------------------------------------------------


def slip(word: str, rng) -> str:
    """One typing error after the first letter: two letters swapped, one lost, doubled or wrong."""
    spots = [i for i in range(1, len(word) - 1) if word[i : i + 2].isalpha()]
    if not spots:
        return word
    i, how = rng.choice(spots), rng.randrange(4)
    a, b = word[i], word[i + 1]
    if how == 0 and a != b:
        return word[:i] + b + a + word[i + 2 :]
    if how == 1:
        return word[:i] + word[i + 1 :]
    if how == 2:
        return word[:i] + a + word[i:]
    wrong = chr(ord("a") + (ord(a.lower()) - ord("a") + rng.randrange(1, 26)) % 26)
    return word[:i] + wrong + word[i + 1 :]


def misspell(prompt: str, subject: str, rng) -> str:
    """The prompt with an error in a name, in lower case, or both."""
    how = rng.randrange(3)
    if how < 2:
        words = (subject if subject in prompt else prompt).split()
        words = [w for w in words if sum(c.isalpha() for c in w) > 3]
        if names := [w for w in words if w[0].isupper()] or words:
            w = rng.choice(names)
            at = prompt.find(w, max(prompt.find(subject), 0))
            prompt = prompt[:at] + slip(w, rng) + prompt[at + len(w) :]
    return prompt.lower() if how else prompt


def other_name(prompt: str, subject: str, facts, rng) -> str | None:
    """The prompt about someone else who shares part of the name."""
    words = subject.split()
    if len(words) < 2 or subject not in prompt:
        return None
    i = rng.randrange(len(words))
    for f in rng.sample(facts, 200):
        new = f["subject"].split()
        if len(new) == len(words) and new[i].lower() != words[i].lower():
            other = " ".join([*words[:i], new[i], *words[i + 1 :]])
            return prompt.replace(subject, other, 1)
    return None


def to_open(data: Facts, i: int, rng) -> list[tuple[str, bool]]:
    """Questions for fact i, and whether its part should open."""
    f = data.facts[i]
    own, others = data.forms.get(f["relation"], []), data.apart[f["relation"]]
    rows = [(f[q], True) for q in ("probe", "paraphrase", "teach")]
    rows += [(p, False) for p in data.closed[i]]
    rows += [(q.format(f["subject"]), True) for q in rng.sample(own, min(2, len(own)))]
    for some in (list(others), data.near[f["relation"]]):
        if some:
            form = rng.choice(others[rng.choice(some)])
            rows.append((form.format(f["subject"]), False))
    if own and others:
        while (g := rng.choice(data.facts))["relation"] not in others:
            pass
        rows.append((rng.choice(own).format(g["subject"]), False))
    out = []
    for prompt, yes in rows:
        u = rng.random()
        if u < 0.4:
            prompt = misspell(prompt, f["subject"], rng)
        elif u > 0.8 and yes:
            near = other_name(prompt, f["subject"], data.facts, rng)
            prompt, yes = (near, False) if near else (prompt, yes)
        out.append((prompt, yes))
    return out


def together(states):
    """Question states as one padded batch on the card, and the place of each last token."""
    h = torch.nn.utils.rnn.pad_sequence(states, batch_first=True).cuda()
    return h, torch.tensor([len(x) - 1 for x in states]).cuda()


def train_key(lm: Frozen, key: Key, a, hard=32, per_step=32, draws=3) -> None:
    """The layers below never change, so the questions go through them once, `draws` sets a fact."""
    data, rng, start = Facts(lm), random.Random(a.seed), time.time()
    # each text with its own answer and seven others: the key must not ask for the answer
    texts = []
    for f in data.facts:
        texts += [f["teach"]]
        texts += [f"{f['probe']} {data.answer(f, rng)}" for _ in range(7)]
    held = []  # in main memory: 3 GB, which the card does not have
    for i in range(0, len(texts), 256):
        held.append([t.cpu() for t in lm.texts(texts[i : i + 256])])
    wide = max(m.shape[1] for _, m in held)
    states = torch.cat([F.pad(h, (0, 0, 0, wide - h.shape[1])) for h, _ in held])
    masks = torch.cat([F.pad(m, (0, wide - m.shape[1])) for _, m in held])
    n = len(data.facts)
    sets = [to_open(data, i, rng) for i in range(n) for _ in range(draws)]
    asked = [p for rows in sets for p, _ in rows]
    size = [len(x) for x in lm.ids(map(lm.chat, asked))]
    kept = [k <= LONGEST for k in size]
    seen = iter(lm.prompts([p for p, ok in zip(asked, kept) if ok]))
    kept = iter(kept)
    sets = [[(next(seen), y) for _, y in rows if next(kept)] for rows in sets]
    print(f"{len(asked)} questions read in {time.time() - start:.0f}s", flush=True)

    def keys_at(at):
        m = masks[at]
        w = int(m.sum(1).max())
        k, matters = key.write(states[at, :w].cuda(), m[:, :w].cuda())
        return F.pad(k, (0, 0, 0, wide - w)), F.pad(matters, (0, wide - w))

    def written(facts, draw=True):
        """Keys of these facts' texts, each with an answer drawn anew."""
        at = facts.cpu() * 8 + (torch.randint(8, (len(facts),)) if draw else 0)
        # thousands of texts a step: their states are read again for the gradient, not kept
        parts = [
            checkpoint(keys_at, x, use_reentrant=False) if draw else keys_at(x)
            for x in at.split(256)
        ]
        return [torch.cat(t) for t in zip(*parts)]

    opt = torch.optim.AdamW(key.parameters(), 1e-3, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 1e-3, a.key_steps)
    recent = []
    for step in range(a.key_steps):
        some = rng.sample(range(n), per_step)
        rows = [(i, *r) for i in some for r in sets[i * draws + rng.randrange(draws)]]
        own = torch.tensor([i for i, _, _ in rows]).cuda()
        yes = torch.tensor([y for _, _, y in rows]).cuda()
        h, last = together([x for _, x, _ in rows])
        if step < 200:  # the hardest of an untrained key mean nothing
            others = torch.randint(n, (len(rows), 64), device="cuda")
        else:
            with torch.no_grad(), torch.autocast("cuda", torch.bfloat16):
                if step % 50 == 0:
                    every = written(torch.arange(n), draw=False)
                score = key.score(*every, h, last).float()
            score[torch.arange(len(rows)), own] = -1e9
            others = score.topk(hard, 1).indices
        cand = torch.cat([own[:, None], others], 1)
        used, where = cand.unique(return_inverse=True)
        k, w = written(used)
        match = torch.einsum("nsd,nftd->nfts", key.ask(h, last), k[where]).amax(-1)
        score = key.pool(match, w[where])
        same = cand == own[:, None]
        want = (same & yes[:, None]).float()
        miss = F.binary_cross_entropy_with_logits(score, want, reduction="none")
        strange, mine = miss.masked_fill(same, 0), miss[:, 0]
        loss = mine[yes].mean() + mine[~yes].mean() + strange.mean()
        loss = loss + strange.topk(8, 1).values.mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
        recent.append(loss.detach())
        if (step + 1) % 250 == 0 or step + 1 == a.key_steps:
            mean, recent = torch.stack(recent).mean().item(), []
            took = time.time() - start
            gb = torch.cuda.max_memory_allocated() / 1e9
            print(f"key {step + 1} loss {mean:.3f} {took:.0f}s {gb:.1f} GB", flush=True)


@torch.no_grad()
def read_key(lm: Frozen, key: Key) -> dict:
    """All development parts present: how often a question opens its own, and any other."""
    facts = load("dev_facts")["facts"]
    keys = [key.write(*lm.texts([f["teach"]])) for f in facts]
    long = max(w.shape[1] for _, w in keys)
    k = torch.cat([F.pad(k, (0, 0, 0, long - k.shape[1])) for k, _ in keys])
    w = torch.cat([F.pad(w, (0, long - w.shape[1])) for _, w in keys])
    out, own = {}, torch.arange(len(facts)).cuda()
    for q in ("edit", "paraphrase", "same_subject", "same_relation"):
        opens = []
        for i in range(0, len(facts), 64):
            h, last = together(lm.prompts([f[q] for f in facts[i : i + 64]]))
            opens.append(key.score(k, w, h, last) > 0)
        opens = torch.cat(opens)
        mine = opens[own, own]
        out[q] = {
            "own": round(mine.float().mean().item(), 4),
            "another": round(
                ((opens.sum(1) - mine.long()) > 0).float().mean().item(), 4
            ),
        }
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--model", default="google/gemma-2-2b-it")
    ap.add_argument("--before", default="<bos>", help="what a text is read after")
    ap.add_argument(
        "--layers",
        type=int,
        nargs=3,
        default=(10, 14, 16),
        help="read a text at; first layer with a part, where the key reads too; end",
    )
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps", type=int, default=10000)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--at-once", type=int, default=16)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--every", type=int, default=500)
    ap.add_argument("--key-steps", type=int, default=4500)
    a = ap.parse_args()
    read, first, last = a.layers
    lm = Frozen(a.model, a.before, read, first, last)
    torch.manual_seed(a.seed)
    c, s = lm.model.config, SHAPE
    dim, summary = c.hidden_size, s["latents"] * s["width"]
    writers = [
        Writer(summary, s["neck"], c.intermediate_size, dim, s["rank"])
        for _ in range(first, last)
    ]
    net = torch.nn.ModuleDict(
        {
            "reader": Reader(dim, s["width"], s["latents"]),
            "key": Key(dim, s["key_width"], lm.skip),
            "writers": torch.nn.ModuleList(writers),
        }
    ).cuda()
    size = sum(p.numel() for p in net.parameters()) / 1e6
    print(f"{size:.1f} million weights, {lm.skip} tokens before a question", flush=True)
    log = train_writers(lm, net, a, a.out.with_suffix(".state.pt"))
    key_log = None
    if a.key_steps:
        torch.manual_seed(a.seed)
        lm.core.layers = lm.core.layers[: first + 1]  # the key reads no further
        torch.cuda.empty_cache()
        train_key(lm, net["key"], a)
        key_log = read_key(lm, net["key"])
        print(key_log)
    shape = dict(model=a.model, system=SYSTEM, before=a.before, skip=lm.skip, **s)
    shape |= dict(read=read, first=first, last=last)
    state = {
        k: v.detach().float().cpu().contiguous() for k, v in net.state_dict().items()
    }
    save_file(state, a.out, {"shape": json.dumps(shape)})
    args = {k: str(v) if isinstance(v, Path) else v for k, v in vars(a).items()}
    report = {"args": args, "writers": log, "key": key_log}
    a.out.with_suffix(".json").write_text(json.dumps(report, indent=1) + "\n")
    print(f"peak {torch.cuda.max_memory_allocated() / 1e9:.1f} GB")


if __name__ == "__main__":
    main()
