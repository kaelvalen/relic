"""Entry 176: thousands of written parts on at once, the model writing its answers itself.

    .venv/bin/python weightsmith/exam.py --draw  # exam_facts.json, once
    .venv/bin/python weightsmith/exam.py --dev   # the 100 facts used during development
    .venv/bin/python weightsmith/exam.py         # exam_facts.json, once, after the entry is pinned

Runs on the Hugging Face model with hooks, as RELIC serves, not on the Weightsmith graph. The
reader, key and writers are the code of export.py with the trained weights. Entry 174's exam is
this file at tag prereg-ss174b.
"""

import argparse
import hashlib
import json
import math
import random
import re
import time

import export  # noqa: F401  puts relic and the confirm scripts on the path
import numpy as np
import torch
from torch import nn

from relic.ledger import HELDOUT_CANARIES
from relic.metrics import sym_kl, word_hit
from relic.model import load_model

NETWORK = export.start_path()
SHA256 = "473d82097c15452ec9f575822815a69674efc0952c7417fee27397bbbebcddf0"
SEED, NEW_TOKENS, BATCH, FACTS = 176, 24, 96, 4000
LAYERS = range(export.FIRST, export.LAST)


class Stop(Exception):
    pass


class Parts:
    """Every written part and key, on the model at once; each prompt opens the ones that fit it."""

    def __init__(self, model, tok):
        self.model, self.tok = model, tok
        scope = {"torch": torch, "nn": nn, "F": nn.functional, "math": math}
        exec(export.READER + export.KEY + export.WRITER, scope)
        dim = model.config.hidden_size
        state = torch.load(NETWORK, map_location="cpu", mmap=True)

        def trained(module, prefix):
            own = {
                k[len(prefix) :]: v for k, v in state.items() if k.startswith(prefix)
            }
            module.load_state_dict(own)
            return module.cuda().eval().float()

        self.reader = trained(
            scope["Reader"](dim, export.WIDTH, export.LATENTS), "reader."
        )
        self.key = trained(scope["Key"](dim, export.KEY_WIDTH, export.SKIP), "key.")
        self.writers = [
            trained(
                scope["Writer"](
                    export.LATENTS * export.WIDTH,
                    export.NECK,
                    model.config.intermediate_size,
                    dim,
                    export.RANK,
                ),
                f"hyper.{i}.write.",
            )
            for i in range(len(LAYERS))
        ]
        self.a = self.b = self.keys = None  # per layer [facts, rank, in], [.., out]
        self.member = self.fits = self.last = None
        layers = model.model.layers
        layers[export.FIRST].register_forward_pre_hook(self._choose, with_kwargs=True)
        for i, n in enumerate(LAYERS):
            layers[n].mlp.down_proj.register_forward_hook(
                lambda _m, args, out, i=i: self._add(i, args[0], out)
            )

    @torch.no_grad()
    def write(self, texts) -> list[float]:
        """One forward pass to layer READ and one through the network per text. Seconds each."""
        got, seconds = {}, []

        def stop(_m, args, kwargs):
            got["h"] = args[0] if args else kwargs["hidden_states"]
            raise Stop

        a, b, keys = [[] for _ in LAYERS], [[] for _ in LAYERS], []
        self.member = None
        handle = self.model.model.layers[export.READ].register_forward_pre_hook(
            stop, with_kwargs=True
        )
        for text in texts:
            torch.cuda.synchronize()
            start = time.perf_counter()
            ids = self.tok(text, add_special_tokens=False, return_tensors="pt")
            try:
                self.model.model(ids["input_ids"].cuda(), use_cache=False)
            except Stop:
                pass
            h, mask = got["h"], torch.ones(1, ids["input_ids"].shape[1]).cuda()
            z = self.reader(h, mask)
            z = torch.cat([z, torch.ones(1, 1).cuda()], -1)[:, None]
            for i, writer in enumerate(self.writers):
                part = writer(z)
                a[i].append(part["a"])
                b[i].append(part["b"].transpose(1, 2))
            keys.append(self.key.write(h, mask))
            torch.cuda.synchronize()
            seconds.append(time.perf_counter() - start)
        handle.remove()
        self.a = [torch.cat(x) for x in a]
        self.b = [torch.cat(x) for x in b]
        longest = max(k.shape[1] for k, _ in keys)
        pad = nn.functional.pad
        self.keys = (
            torch.cat([pad(k, (0, 0, 0, longest - k.shape[1])) for k, _ in keys]),
            torch.cat([pad(w, (0, longest - w.shape[1])) for _, w in keys]),
        )
        return seconds

    def _choose(self, _module, args, kwargs):
        h = args[0] if args else kwargs["hidden_states"]
        if self.member is None or h.shape[1] == 1:
            return  # writing tokens after the prompt: the choice stands
        # prompts are padded on the left; the key was trained with them starting at 0
        rows = [
            torch.cat([x[-n:], x[:-n]]) for x, n in zip(h, (self.last + 1).tolist())
        ]
        with torch.autocast("cuda", enabled=False):
            score = self.key.score(*self.keys, torch.stack(rows), self.last)
        self.fits = ((score > 0) & self.member).float()

    def _add(self, i, h, out):
        if self.member is None:
            return out
        with torch.autocast("cuda", enabled=False):
            x = torch.einsum("fri,bti->btfr", self.a[i], h.float())
            x = x * self.fits[:, None, :, None]  # before B: all at once needs 5 GB
            x = 2.0 * torch.einsum("fro,btfr->bto", self.b[i], x)
            return (out.float() + x).to(out.dtype)

    def encode(self, prompts):
        enc = self.tok(
            [export.chat(self.tok, p) for p in prompts],
            return_tensors="pt",
            padding=True,
            add_special_tokens=False,
        ).to("cuda")
        self.last = enc["attention_mask"].sum(1) - 1
        return enc

    @torch.no_grad()
    def answer(self, prompts, member=None):
        """Answers, and which parts opened. member[i, f]: may part f open for prompt i; None: no parts."""
        texts, opened = [], []
        for i in range(0, len(prompts), BATCH):
            enc = self.encode(prompts[i : i + BATCH])
            self.member = None if member is None else member[i : i + BATCH].cuda()
            out = self.model.generate(
                **enc, max_new_tokens=NEW_TOKENS, do_sample=False
            )[:, enc["input_ids"].shape[1] :]
            texts += [
                t.strip() for t in self.tok.batch_decode(out, skip_special_tokens=True)
            ]
            if member is not None:
                opened.append(self.fits.bool().cpu())
        self.member = None
        return texts, torch.cat(opened) if opened else None

    @torch.no_grad()
    def canaries(self, on):
        logits = []
        for member in (None, on.expand(len(HELDOUT_CANARIES), -1).cuda()):
            enc = self.encode(HELDOUT_CANARIES)
            self.member = member
            logits.append(self.model(**enc).logits[:, -1].float())
        self.member = None
        return float(np.mean([sym_kl(x, y) for x, y in zip(*logits)]))


def with_prompts(pairs) -> list[dict]:
    """The four prompts of each fact. Other subjects' prompts name none of these facts' subjects."""
    rng = random.Random(SEED)
    rng.shuffle(pairs)
    subjects = [f["subject"] for f, _ in pairs]
    facts = []
    for f, r in pairs:
        mine = r["requested_rewrite"]
        assert mine["subject"] == f["subject"]
        near = list(r["neighborhood_prompts"])
        rng.shuffle(near)
        near = next((q for q in near if not any(s in q for s in subjects)), None)
        if near is None:
            continue
        other = mine
        while other["relation_id"] == mine["relation_id"]:
            other = rng.choice(pairs)[1]["requested_rewrite"]
        facts.append(
            {
                **{k: f[k] for k in ("subject", "answer", "teach")},
                "relation": mine["relation_id"],
                "edit": f["probe"],
                "paraphrase": f["paraphrase"],
                "same_relation": near,
                "same_subject": other["prompt"].format(f["subject"]),
            }
        )
    return facts


def draw(count: int = FACTS, seed: int = SEED, before: dict | None = None) -> dict:
    """Facts whose subject no training or development prompt or text names, nor entry 174's exam asked.

    `before`: an earlier draw whose facts and questions are left out as well."""
    from adapter_only import CONFIRM, draw_facts
    from notless_eval import fresh170_facts, fresh175_facts

    used = {f["subject"] for f in export.draw()[0]}
    for get in (fresh170_facts, fresh175_facts):
        used |= {f["subject"] for d in ("counterfact", "zsre") for f in get(d)[0]}
    before = before or {"facts": [], "unrelated": []}
    used |= {f["subject"] for f in before["facts"]}
    sets, records, _ = draw_facts(2 * count, seed=seed, exclude=used)
    lines = (export.HERE / "prompts.jsonl").read_text().splitlines()
    seen = "\n".join(f"{r['prompt']}\n{r['text']}" for r in map(json.loads, lines))

    def named(subject):
        whole = rf"(?<!\w){re.escape(subject)}(?!\w)"
        return subject in seen and re.search(whole, seen) is not None

    pairs = [(f, r) for f, r in zip(sets["cf"], records) if not named(f["subject"])]
    facts = with_prompts(pairs[: count + count // 4])[:count]
    assert len(facts) == count == len({f["subject"] for f in facts})
    zsre = json.loads((CONFIRM / "raw/zsre.json").read_text())
    by_src = {r["src"].strip(): r["loc"] for r in zsre}
    asked = {by_src[f["probe"]] for f in fresh175_facts("zsre")[0]}
    asked |= set(before["unrelated"])
    rest = sorted({r["loc"] for r in zsre} - asked)
    random.Random(seed).shuffle(rest)
    subjects = [f["subject"] for f in facts]
    rest = [q for q in rest if not any(s.lower() in q.lower() for s in subjects)]
    return {"facts": facts, "unrelated": rest[:1000]}


def facts_of(dev: bool):
    """Facts with their four prompts, and the unrelated questions."""
    if not dev:
        drawn = json.loads((export.HERE / "exam_facts.json").read_text())
        return drawn["facts"], drawn["unrelated"]
    facts, records, questions = export.draw()
    cut = slice(export.FIRST_POOL, export.FIRST_POOL + export.UNSEEN)
    subjects = {f["subject"] for f in facts}
    unrelated = [q for q, s in questions if s not in subjects]
    unrelated = random.Random(SEED).sample(unrelated, 100)
    return with_prompts(list(zip(facts[cut], records[cut]))), unrelated


KINDS = ("edit", "paraphrase", "same_relation", "same_subject")


def lower(values) -> float:
    """One-sided 95% bootstrap lower bound of the mean over facts."""
    v = np.asarray(values, float)
    rng = np.random.default_rng(SEED)
    means = [v[rng.integers(0, len(v), len(v))].mean() for _ in range(10_000)]
    return round(float(np.percentile(means, 5)), 4)


def reading(values) -> dict:
    return {
        "mean": round(float(np.mean(values)), 4),
        "lower": lower(values),
        "n": len(values),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dev", action="store_true")
    ap.add_argument("--draw", action="store_true")
    a = ap.parse_args()
    dev = a.dev
    if a.draw:
        with open(export.HERE / "exam_facts.json", "x") as f:
            json.dump(draw(), f, ensure_ascii=False, indent=0)
        return
    dest = export.HERE / ("exam_176_dev.json" if dev else "exam_176.json")
    assert dev or not dest.exists(), f"{dest} exists: the exam runs once"
    digest = hashlib.sha256(NETWORK.read_bytes()).hexdigest()
    assert digest == SHA256, digest
    facts, unrelated = facts_of(dev)
    n = len(facts)
    tok, model = load_model(export.MODEL)
    tok.padding_side = "left"
    parts = Parts(model, tok)
    seconds = parts.write([f["teach"] for f in facts])
    asked = [f[k] for k in KINDS for f in facts]
    base, _ = parts.answer(asked)
    owner = torch.arange(n).repeat(len(KINDS))
    result = {
        "facts": n,
        "network": SHA256,
        "write_seconds_median": round(float(np.median(seconds)), 4),
        "part_floats": sum(x[0].numel() for x in parts.a + parts.b),
        "key_floats": sum(x[0].numel() for x in parts.keys),
        "base_word_hit": {
            k: float(
                np.mean(
                    [
                        word_hit(base[i * n + j], f["answer"])
                        for j, f in enumerate(facts)
                    ]
                )
            )
            for i, k in enumerate(KINDS[:2])
        },
        "on": {},
    }
    answers = {"base": base}

    def save():  # after every condition: a stopped run leaves what it read
        dest.write_text(
            json.dumps(result | {"answers": answers}, ensure_ascii=False, indent=0)
        )

    for size in (1, 100) if dev else (1, 1000, FACTS):
        group = torch.arange(n) // size
        member = group[owner][:, None] == group[None]
        texts, opened = parts.answer(asked, member)
        answers[str(size)] = texts
        row = {"parts_open_per_prompt": float(opened.sum(1).float().mean())}
        for i, k in enumerate(KINDS):
            at = range(i * n, (i + 1) * n)
            if i < 2:
                ok = [word_hit(texts[j], facts[j % n]["answer"]) for j in at]
            else:
                ok = [texts[j] == base[j] for j in at]
            mine = opened[list(at)]
            row[k] = reading(ok) | {
                "own_part_open": float(mine[range(n), range(n)].float().mean())
            }
        row["canary_divergence"] = [
            round(parts.canaries(group == g), 4)
            for g in range(min(8, int(group.max()) + 1))
        ]
        result["on"][size] = row
        save()
        print(size, json.dumps(row), flush=True)

    everything = torch.ones(len(unrelated), n, dtype=torch.bool)
    plain, _ = parts.answer(unrelated)
    texts, opened = parts.answer(unrelated, everything)
    result["unrelated"] = reading([x == y for x, y in zip(texts, plain)]) | {
        "parts_open_per_prompt": float(opened.sum(1).float().mean())
    }
    answers["unrelated_base"], answers["unrelated"] = plain, texts

    # half of the parts leave; the others and the unedited answers should not notice
    gone = torch.zeros(n, dtype=torch.bool)
    gone[random.Random(SEED).sample(range(n), n // 2)] = True
    texts, _ = parts.answer(asked[: 2 * n], (~gone).expand(2 * n, n))
    full = answers[str(n)]
    out = gone[owner[: 2 * n]].tolist()
    result["removal"] = {
        "removed_back_to_base": reading(
            [t == b for t, b, g in zip(texts, base, out) if g]
        ),
        "removed_still_said": {
            name: reading(
                [word_hit(t[j], facts[j % n]["answer"]) for j in range(2 * n) if out[j]]
            )
            for name, t in (("after", texts), ("unedited", base))
        },
        "remaining_unchanged": reading(
            [t == f for t, f, g in zip(texts, full, out) if not g]
        ),
    }
    answers["after_removal"] = texts
    r = result["on"][n]
    result["rule"] = {
        "i": r["edit"]["lower"] >= 0.85,
        "ii": r["paraphrase"]["lower"] >= 0.80,
        "iii": min(r["same_relation"]["lower"], r["same_subject"]["lower"]) >= 0.90,
        "iv": result["unrelated"]["lower"] >= 0.98,
    }
    save()
    print(json.dumps({k: v for k, v in result.items() if k != "on"}, indent=1))


if __name__ == "__main__":
    main()
