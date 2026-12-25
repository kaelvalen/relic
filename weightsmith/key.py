"""Train the key: does a prompt ask about a part's text? About a minute on the states of cache.py.

    .venv/bin/python weightsmith/key.py
    .venv/bin/python weightsmith/key.py --typos
    .venv/bin/python weightsmith/key.py --newline

Each prompt learns against the 32 training texts it confuses most, not random ones: with random
strangers and hundreds of parts on, nearly every paraphrase opened a stranger's part. 300
training facts are held out to read the result. Writes export.start_path(): the key together
with the reader and writers of joint-3000.pt, and export.network_path(), those alone.

--typos: two in five prompts are misspelled or in lower case, those the key must stay shut for as
well, and up to one in five asks about someone who shares only part of the name. Trains twice as long and writes only network-typos.safetensors, next to the network.

--newline: the same, and the key reads the text after a new line. Without it the first token of a
text has the same state whatever the word, and "Nissan Prius" opened the part of "Toyota Prius".
Writes network-newline.safetensors.

--answers popular.json: the same, and each text is read with eight answers, its own and seven names
or words of many_answers.py. Without it the key looked for an unfamiliar answer in the question,
and stayed shut. Goes to the network of many_answers.py: writes network-answers.safetensors.

--answers popular.json --questions: the same, and each fact is asked about with the questions of
key_questions.py: two of its own, one of another relation about its subject, and one of its own
about somebody else, for which it stays shut. Goes to the network of prereg SS195: writes
network-two-questions.safetensors.
"""

import argparse
import json
import math
import random
import time
from pathlib import Path

import export
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

NETWORK = export.STORE / "weights" / export.SLUG / "joint-3000.pt"
STEPS, FACTS, HARD, HELD_OUT = 1500, 32, 32, 300
TYPOS_PATH = export.network_path().with_name("network-typos.safetensors")
NEWLINE_PATH = export.network_path().with_name("network-newline.safetensors")
ANSWERS_PATH = export.network_path().with_name("network-answers.safetensors")
MANY_PATH = export.network_path().with_name("network-many-answers-long.safetensors")
TWO_PATH = export.network_path().with_name("network-two-many.safetensors")
ASKED_PATH = export.network_path().with_name("network-two-questions.safetensors")
VARIANTS, T_WIDE = 8, 32  # texts a fact is read with, and their longest


def slip(word: str, rng) -> str:
    """One typing error after the first letter: two letters swapped, one lost, doubled or wrong."""
    spots = [i for i in range(1, len(word) - 1) if word[i : i + 2].isalpha()]
    if not spots:
        return word
    i, how = int(rng.choice(spots)), rng.integers(4)
    a, b = word[i], word[i + 1]
    if how == 0 and a != b:
        return word[:i] + b + a + word[i + 2 :]
    if how == 1:
        return word[:i] + word[i + 1 :]
    if how == 2:
        return word[:i] + a + word[i:]
    wrong = chr(ord("a") + (ord(a.lower()) - ord("a") + rng.integers(1, 26)) % 26)
    return word[:i] + wrong + word[i + 1 :]


def misspell(prompt: str, subject: str, rng) -> str:
    """The prompt with an error in a name, in lower case, or both; numbers stay as they are."""
    how = rng.integers(3)
    if how < 2:
        words = (subject if subject in prompt else prompt).split()
        words = [w for w in words if sum(c.isalpha() for c in w) > 3]
        names = [w for w in words if w[0].isupper()] or words
        if names:
            w = names[rng.integers(len(names))]
            at = prompt.find(w, max(prompt.find(subject), 0))
            prompt = prompt[:at] + slip(w, rng) + prompt[at + len(w) :]
    return prompt.lower() if how else prompt


def other_name(prompt: str, subject: str, subjects, rng) -> str | None:
    """The prompt about someone else who shares part of the name: one word from another subject."""
    words = subject.split()
    if len(words) < 2 or subject not in prompt:
        return None
    i = int(rng.integers(len(words)))
    for j in rng.permutation(len(subjects))[:200]:
        new = subjects[j].split()
        if len(new) == len(words) and new[i].lower() != words[i].lower():
            return prompt.replace(
                subject, " ".join([*words[:i], new[i], *words[i + 1 :]]), 1
            )
    return None


@torch.no_grad()
def states_of(prompts, tok, model):
    """What cache.py keeps of a prompt: its token states entering layer FIRST, and its last place."""
    core, seen = model.model, {}

    class Stop(Exception):
        pass

    def stop(_m, args, kwargs):
        seen["h"] = args[0] if args else kwargs["hidden_states"]
        raise Stop

    hook = core.layers[export.FIRST].register_forward_pre_hook(stop, with_kwargs=True)
    ids = [
        tok(export.chat(tok, p), add_special_tokens=False)["input_ids"] for p in prompts
    ]
    out = torch.zeros(
        len(ids), export.T, model.config.hidden_size, dtype=torch.bfloat16
    )
    last = torch.tensor([len(x) - 1 for x in ids])
    order = [i for i in np.argsort([len(x) for x in ids]) if len(ids[i]) <= export.T]
    for b in range(0, len(order), 256):
        rows = order[b : b + 256]
        width = max(len(ids[i]) for i in rows)
        x = torch.tensor(
            [ids[i] + [tok.pad_token_id] * (width - len(ids[i])) for i in rows]
        )
        mask = torch.arange(width)[None] <= last[rows][:, None]
        try:
            core(input_ids=x.cuda(), attention_mask=mask.long().cuda(), use_cache=False)
        except Stop:
            out[rows, :width] = seen["h"].bfloat16().cpu()
    hook.remove()
    return out, last


@torch.no_grad()
def after(before: str, ids, mask, tok, model):
    """The texts' states entering layer READ, as Parts.write reads them for the key."""
    pre = tok(before, add_special_tokens=False)["input_ids"] if before else []
    seen, out = {}, []
    hook = model.model.layers[export.READ].register_forward_pre_hook(
        lambda _m, a, kw: seen.update(h=a[0] if a else kw["hidden_states"]),
        with_kwargs=True,
    )
    for x, m in zip(torch.tensor(ids).split(256), mask.split(256)):
        x = torch.cat([x.new_tensor([pre]).expand(len(x), -1), x], 1).cuda()
        m = torch.cat([m.new_ones(len(m), len(pre)), m], 1)
        model.model(input_ids=x, attention_mask=m, use_cache=False)
        out.append(seen["h"][:, len(pre) :].bfloat16())
    hook.remove()
    return torch.cat(out)


def with_answers(taught, held, tok, model, path):
    """States and masks [fact, variant, token] of each text with its own and other answers.

    The `held` facts get answers that neither this key nor the network was trained on.
    """
    from many_answers import answers_of

    fact_of = {f["teach"]: f for f in export.draw()[0]}
    pools, new, names = answers_of(path, tok, list(fact_of.values()))
    unseen = names + sorted(set().union(*new.values()))
    rng, texts = random.Random(4), []
    for i, t in enumerate(taught):
        rows = [t]
        while len(rows) < VARIANTS:
            pool = (
                unseen if i in held else pools[rng.choice(("names", "names", "words"))]
            )
            row = f"{fact_of[t]['probe']} {rng.choice(pool)}"
            if len(tok(row)["input_ids"]) <= T_WIDE:
                rows.append(row)
        texts += rows
    ids = tok(texts, add_special_tokens=False)["input_ids"]
    x = np.array([r + [tok.pad_token_id] * (T_WIDE - len(r)) for r in ids])
    mask = torch.tensor([[1] * len(r) + [0] * (T_WIDE - len(r)) for r in ids]).cuda()
    # in main memory: the graphics card does not hold them twice next to the model
    states = torch.cat(
        [
            after("\n", x[i : i + 2048], mask[i : i + 2048], tok, model).cpu()
            for i in range(0, len(x), 2048)
        ]
    )
    return states.unflatten(0, (-1, VARIANTS)), mask.unflatten(0, (-1, VARIANTS)), texts


def question_rows(facts, rng) -> list:
    """(fact's place in `facts`, question, whether its part should open)."""
    made = json.loads((export.HERE / "key_questions.json").read_text())
    forms = {r: fs for r, fs in made["forms"].items() if fs}
    mixed = {frozenset(p) for p in made["mixed"]}
    apart = {
        r: [o for o in forms if o != r and frozenset((r, o)) not in mixed]
        for r in {f["relation"] for f in facts}
    }
    rows = []
    for i, f in enumerate(facts):
        own, others = forms.get(f["relation"], []), apart[f["relation"]]
        for form in rng.sample(own, min(2, len(own))):
            rows.append((i, form.format(f["subject"]), True))
        if others:
            form = rng.choice(forms[rng.choice(others)])
            rows.append((i, form.format(f["subject"]), False))
        if own and others:
            # their own part must stay shut for it too, so not somebody with the same question
            while (g := rng.choice(facts))["relation"] not in others:
                pass
            rows.append((i, rng.choice(own).format(g["subject"]), False))
    return rows


def main(
    typos: bool,
    newline: bool = False,
    ripple: Path | None = None,
    questions: bool = False,
) -> None:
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

    steps, plain_text = STEPS, text
    if typos:
        from relic.model import load_model

        steps = 2 * STEPS
        rng = np.random.default_rng(2)
        tok, model = load_model(export.MODEL)
        head, tail = export.chat(tok, "@@").split("@@")
        said = [
            t.split(head)[1]
            for t in tok.batch_decode([r[: n + 1] for r, n in zip(x, last.tolist())])
        ]
        assert all(t.endswith(tail) for t in said)
        said = [t[: -len(tail)] for t in said]
        fact_of = {f["teach"]: f for f in export.draw()[0]}
        subject_of = {t: f["subject"] for t, f in fact_of.items()}
        taught = tok.batch_decode(
            [t[: int(m.sum())] for t, m in zip(ids("text", export.T_TEXT)[first], mask)]
        )
        subjects = [subject_of[t] for t in taught]
        if questions:
            more = question_rows([fact_of[t] for t in taught], random.Random(5))
            print(f"{len(more)} questions, such as", *more[:6], sep="\n  ")
            h, at = states_of([q for _, q, _ in more], tok, model)
            fits = [i for i, n in enumerate(at.tolist()) if n < export.T]
            more = [more[i] for i in fits]
            plain_rows = len(prompts)
            prompts = torch.cat([prompts, h[fits]])
            last = torch.cat([last, at[fits].cuda()])
            fact = torch.cat([fact, torch.tensor([f for f, _, _ in more]).cuda()])
            learn = torch.cat([learn, torch.tensor([y for _, _, y in more]).cuda()])
            said += [q for _, q, _ in more]
            rows = [np.where(fact.cpu().numpy() == f)[0] for f in range(len(first))]
        wrong = [misspell(p, subjects[f], rng) for p, f in zip(said, fact.tolist())]
        near = [
            other_name(p, subjects[f], subjects, rng)
            for p, f in zip(said, fact.tolist())
        ]
        plain, _ = states_of(said[:512], tok, model)
        gap = [
            (plain[i, : n + 1].float() - prompts[i, : n + 1].float()).abs().max().item()
            / prompts[i, : n + 1].float().abs().max().item()
            for i, n in enumerate(last[:512].tolist())
        ]
        print(
            f"states against the cache: largest gap {max(gap):.3f} of the largest state"
        )
        noisy, noisy_last = states_of(wrong, tok, model)
        near = [p if y else None for p, y in zip(near, learn.tolist())]
        near_states, near_last = states_of([p or "" for p in near], tok, model)
        has_near = torch.tensor([p is not None for p in near]) & (near_last < export.T)
        near_last = near_last.cuda()
        fits = noisy_last < export.T  # a longer one keeps its clean form
        noisy[~fits], noisy_last[~fits] = prompts[~fits], last.cpu()[~fits]
        noisy_last = noisy_last.cuda()
        print(
            f"{len(wrong)} misspelled prompts, {int((~fits).sum())} too long; for example:",
            *wrong[:6],
            sep="\n  ",
        )
        print("someone else's name:", *[p for p in near[:12] if p][:3], sep="\n  ")
        if newline:
            text = after("\n", ids("text", export.T_TEXT)[first], mask, tok, model)
        if ripple:
            steps = 3 * STEPS
            many, many_mask, texts = with_answers(
                taught, set(held.tolist()), tok, model, ripple
            )
            print("texts:", *texts[VARIANTS : VARIANTS + 3], sep="\n  ")
        del model
        torch.cuda.empty_cache()
        if ripple:
            many = many.cuda()
            text, mask = many[:, 0], many_mask[:, 0]
            plain_text = text  # the key before reads after a new line too

    scope = {"torch": torch, "nn": nn, "F": F, "math": math}
    exec(export.KEY, scope)
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    key = scope["Key"](prompts.shape[-1], export.KEY_WIDTH, export.SKIP).cuda()
    opt = torch.optim.AdamW(key.parameters(), 1e-3, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 1e-3, steps)

    def shown(facts):
        """The facts' texts: with an answer drawn anew each time, if there are more."""
        if not ripple:
            return text[facts], mask[facts]
        v = torch.randint(VARIANTS, (len(facts),), device="cuda")
        return many[facts, v], many_mask[facts, v]

    def written(facts):
        out = [key.write(*shown(f)) for f in facts.split(512)]
        return [torch.cat(t) for t in zip(*out)]

    start = time.time()
    for step in range(steps):
        i = np.concatenate([rows[f] for f in rng.choice(train, FACTS, replace=False)])
        i = torch.tensor(i)
        h, at, own, yes = prompts[i].cuda(), last[i], fact[i], learn[i]
        if typos:
            draw = torch.tensor(rng.random(len(i)))
            use = draw < 0.4
            h[use], at[use] = noisy[i[use]].cuda(), noisy_last[i[use]]
            use = (draw > 0.8) & has_near[i]  # part of the name is not the name
            h[use], at[use] = near_states[i[use]].cuda(), near_last[i[use]]
            yes = yes & ~use.cuda()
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
        k, w = key.write(*shown(used))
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

    if ripple:  # before the readings, so that a fault there loses nothing
        from safetensors.torch import save_file

        with safe_open(TWO_PATH if questions else MANY_PATH, "pt") as f:
            meta, full = f.metadata(), {n: f.get_tensor(n) for n in f.keys()}
        assert json.loads(meta["shape"])["before_key"] == "\n"
        full |= {
            f"key.{n}": v.detach().float().cpu() for n, v in key.state_dict().items()
        }
        save_file(full, ASKED_PATH if questions else ANSWERS_PATH, meta)

    everyone = torch.tensor(np.concatenate([held, train])).cuda()
    i = torch.tensor(np.concatenate([rows[f] for f in held]))
    own, yes = everyone[None] == fact[i][:, None], learn[i]

    @torch.no_grad()
    def read(name, key, h, at, i, own, yes, text=text, mask=mask):
        every = [key.write(text[f], mask[f]) for f in everyone.split(512)]
        every = [torch.cat(t) for t in zip(*every)]
        score = [key.score(*every, h[b].cuda(), at[b]) for b in i.split(64)]
        opens = torch.cat(score) > 0
        print(
            f"{name}: own part opens for its questions {opens[own][yes].float().mean():.3f}, "
            f"for its other prompts {opens[own][~yes].float().mean():.3f}; "
            f"a stranger opens {(opens & ~own).any(1).float().mean():.3f}"
        )

    print(
        f"{time.time() - start:.0f} s; {HELD_OUT} held-out facts, {len(everyone)} parts on"
    )
    read("clean", key, prompts, last, i, own, yes)
    if typos:
        before = scope["Key"](prompts.shape[-1], export.KEY_WIDTH, export.SKIP).cuda()
        old = TYPOS_PATH if newline else export.network_path()
        old = NEWLINE_PATH if ripple else old
        old = safe_open(TWO_PATH if questions else old, "pt")
        before.load_state_dict(
            {k[4:]: old.get_tensor(k) for k in old.keys() if k.startswith("key.")}
        )
        some = has_near[i]  # questions that would open the part, were the name the same
        for name, k, t in (
            ("the key before", before, plain_text),
            ("this key", key, text),
        ):
            read(f"{name}, clean", k, prompts, last, i, own, yes, t)
            read(f"{name}, misspelled", k, noisy, noisy_last, i, own, yes, t)
            read(
                f"{name}, someone else's name ({int(some.sum())})",
                k,
                near_states,
                near_last,
                i[some],
                own[some],
                yes[some],
                t,
            )
    if ripple:
        with torch.no_grad():
            for name, k in (("the key before", before), ("this key", key)):
                if questions:
                    q = i >= plain_rows
                    read(f"{name}, questions", k, prompts, last, i[q], own[q], yes[q])
                read(
                    f"{name}, new answers",
                    k,
                    prompts,
                    last,
                    i,
                    own,
                    yes,
                    many[:, 1],
                    many_mask[:, 1],
                )
                h = torch.tensor(held).cuda().repeat_interleave(VARIANTS - 1)
                v = torch.arange(1, VARIANTS).repeat(len(held)).cuda()
                size = many_mask[h, v].sum(1) - many_mask[h, 0].sum(1)
                keys, matters = k.write(many[h, v], many_mask[h, v])
                opens = []
                for f, a, b in zip(h.tolist(), keys, matters):
                    q = torch.tensor([r for r in rows[f] if learn[r]])
                    opens.append(
                        (k.score(a[None], b[None], prompts[q].cuda(), last[q]) > 0)
                        .float()
                        .mean()
                    )
                opens = torch.stack(opens)
                for lo, hi in ((-99, 0), (1, 3), (4, 99)):
                    some = (size >= lo) & (size <= hi)
                    print(
                        f"  {lo} to {hi} tokens longer than its own answer: {opens[some].mean():.3f} of {int(some.sum())}"
                    )
        return
    network = torch.load(NETWORK, map_location="cpu", mmap=True)
    base = export.STORE / "weights" / export.SLUG / "one-part-5000.pt"
    full = torch.load(base, map_location="cpu", mmap=True)  # the frozen layers
    full |= {k: v for k, v in network.items() if not k.startswith("key.")}
    full |= {f"key.{k}": v.detach().cpu() for k, v in key.state_dict().items()}
    if typos:
        if newline:
            export.save_network(full, NEWLINE_PATH, before_key="\n")
        else:
            export.save_network(full, TYPOS_PATH)
        return
    torch.save({k: v.clone() for k, v in full.items()}, export.start_path())
    export.save_network(full, export.network_path())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--typos", action="store_true")
    ap.add_argument("--newline", action="store_true")
    ap.add_argument("--answers", type=Path)
    ap.add_argument("--questions", action="store_true", help="with --answers")
    a = ap.parse_args()
    newline = a.newline or a.answers is not None
    main(a.typos or newline, newline, a.answers, a.questions)
