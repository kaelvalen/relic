"""Tune GRACE and WISE on Gemma 2 2B: which settings are used against RELIC.

    gpu rivals/tune.py --easyedit CLONE --out DIR           # everything; goes on after a stop
    gpu rivals/tune.py --easyedit CLONE --out DIR --one grace --setting '{"layer": 25}' --facts 2

CLONE is github.com/zjunlp/EasyEdit at 872503e with rivals/easyedit.patch, in an environment of its
own. The facts are the last 100 of data/dev_facts.json; no comparison reads them. Facts are written
one after the other into the same model, then all are asked. First every setting on 20 facts, then
the best on all 100. Each setting runs in a process of its own and leaves one file.
"""

import argparse
import contextlib
import copy
import io
import json
import re
import subprocess
import sys
import time
from pathlib import Path

RELIC = Path(__file__).resolve().parent.parent
MODEL, SYSTEM = "google/gemma-2-2b-it", "Answer briefly."
KEPT = ("same_subject", "same_relation", "unrelated")
# radii around the distances between keys on this model: other edits are 3 to 6 apart
GRACE = [{"layer": n, "eps": e} for n in (18, 22, 25) for e in (1.0, 2.0, 3.5, 5.0)]
WISE = [
    {"layer": n, **more}
    for n in (16, 19, 21, 23)
    for more in (
        {"edit_lr": 1.0, "n_iter": 70, "beta": 20.0},  # EasyEdit's for most models
        {"edit_lr": 0.9, "n_iter": 30, "beta": 10.0},  # and for Llama 3.1
        # its gate stays shut for short prompts at 0.88
        {"edit_lr": 1.0, "n_iter": 70, "beta": 20.0, "act_ratio": 0.7},
    )
]


def repeats(answer: str) -> bool:
    """A word of three letters or more said three times within 24 tokens."""
    words = re.findall(r"\w{3,}", answer.lower())
    return any(words.count(w) >= 3 for w in set(words) - {"the", "and"})


def score(r: dict) -> float:
    return (r["edit"] + r["paraphrase"] + sum(r[k] for k in KEPT) / 3) / 3


def run(a) -> dict:
    """One setting: write the facts, ask everything."""
    sys.path[:0] = [str(a.easyedit), str(RELIC)]
    import numpy as np
    import torch
    from easyeditor import GraceHyperParams, WISEHyperParams
    from easyeditor.models.grace.grace_main import apply_grace_to_model
    from easyeditor.models.wise.wise_main import apply_wise_to_model

    from relic.metrics import word_hit
    from relic.model import GEMMA2_CHAT, chat_batch, load_model

    torch.manual_seed(0)
    np.random.seed(0)
    dev = json.loads((RELIC / "data/dev_facts.json").read_text())
    facts = dev["facts"][-100:][: a.facts]
    free = dev["unrelated"][-100:][: a.facts]
    locs = json.loads((RELIC / "data/dev_new_kinds.json").read_text())
    tok, model = load_model(MODEL)
    model.requires_grad_(False)
    # what the editors see: a prompt is encoded to the very tokens it is served with
    seen = copy.deepcopy(tok)
    seen.padding_side, seen.eos_token = "right", "<end_of_turn>"
    seen.chat_template = GEMMA2_CHAT.replace("{{ bos_token }}", "").replace(
        "ns.system + m[", f"'{SYSTEM}\n\n' + m["
    )

    def chat(prompt):
        turn = [{"role": "user", "content": prompt}]
        return seen.apply_chat_template(
            turn, tokenize=False, add_generation_prompt=True
        )

    def turns(prompt):
        return [
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": prompt},
        ]

    served = tok.apply_chat_template(turns("Hi"), add_generation_prompt=True)
    served = served["input_ids"] if hasattr(served, "keys") else served
    assert seen(chat("Hi"))["input_ids"] == list(served)
    many = 16 if a.one == "grace" else 1  # WISE decides for a whole batch at once

    def ask(prompts):
        out = []
        for i in range(0, len(prompts), many):
            for m in model.modules():
                if type(m).__name__ == "GRACEAdapter":
                    m.key_id = -1
            some = [turns(p) for p in prompts[i : i + many]]
            out += chat_batch(tok, model, some, 24, many)
        return out

    asked = {
        k: [f[k] for f in facts] for k in ("edit", "paraphrase", *KEPT) if k != KEPT[2]
    }
    asked["unrelated"] = free
    plain = {k: ask(asked[k]) for k in KEPT}

    s = dict(a.setting)
    layer = f"model.layers[{s.pop('layer')}].mlp.down_proj.weight"
    cls = GraceHyperParams if a.one == "grace" else WISEHyperParams
    h = cls.from_hparams(str(a.easyedit / f"hparams/{a.one.upper()}/llama3.2-3b.yaml"))
    s |= {"model_name": MODEL, "device": 0, "inner_params": [layer]}
    s |= {"use_chat_template": True, "sequential_edit": True}
    for k, v in s.items():
        setattr(h, k, v)
    apply = apply_grace_to_model if a.one == "grace" else apply_wise_to_model
    seconds, failed = [], 0
    torch.cuda.reset_peak_memory_stats()
    for i, f in enumerate(facts):
        q = locs[i]
        fact = {"prompt": f["edit"], "subject": f["subject"], "target_new": f["answer"]}
        if a.one == "wise":  # its chat path leaves both of these out
            fact["target_new"] += "<end_of_turn>"
            loc = q["loc"].removeprefix("nq question: ") + "?"
            fact["loc_prompt"] = f"{chat(loc)}{q['loc_ans']}"
        start = time.time()
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                apply(model, seen, [fact], h)
        except torch.OutOfMemoryError:
            failed += 1
            for m in model.modules():
                if type(m).__name__ == "WISEAdapter":
                    m.editing = m.training = False
                    m.new_weight.grad = None
                    m.new_weight_layer_output = m.original_layer_output = None
            torch.cuda.empty_cache()
        torch.cuda.synchronize()
        seconds.append(time.time() - start)
    out = {"method": a.one, "setting": a.setting, "facts": len(facts)}
    said = {k: ask(v) for k, v in asked.items()}
    for k in ("edit", "paraphrase"):
        hits = [word_hit(x, f["answer"]) for x, f in zip(said[k], facts)]
        loops = [repeats(x) for x in said[k]]
        out[f"{k}, repeated"] = sum(h and r for h, r in zip(hits, loops)) / len(facts)
        out[k] = sum(h and not r for h, r in zip(hits, loops)) / len(facts)
    for k in KEPT:
        out[k] = sum(x == y for x, y in zip(plain[k], said[k])) / len(facts)
    out["leaks"] = sum(
        word_hit(y, f["answer"]) and not word_hit(x, f["answer"])
        for k in KEPT[:2]
        for x, y, f in zip(plain[k], said[k], facts)
    )
    out |= {"score": score(out), "did not fit": failed}
    out["seconds a fact"] = round(float(np.median(seconds)), 2)
    out["peak_gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 2)
    out["said"] = {k: v[:20] for k, v in said.items()}
    return out


def each(a, method: str, settings: list[dict], facts: int) -> list[dict]:
    rows = []
    for s in settings:
        name = f"{method}-{facts}-" + "-".join(f"{k}{v}" for k, v in s.items())
        path = a.out / f"{name}.json"
        if not path.exists():
            args = ["--easyedit", a.easyedit, "--out", path, "--one", method]
            args += ["--setting", json.dumps(s), "--facts", facts]
            with (a.out / f"{name}.log").open("w") as log:
                cmd = [sys.executable, "-W", "ignore", __file__, *map(str, args)]
                code = subprocess.run(cmd, stdout=log, stderr=log).returncode
            if code:
                print(f"{name}: FAILED, exit {code}", flush=True)
                continue
        r = json.loads(path.read_text())
        rows.append(r)
        shown = {k: v for k, v in r.items() if k not in ("said", "method", "setting")}
        print(name, json.dumps(shown), flush=True)
    return sorted(rows, key=lambda r: -r["score"])


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--easyedit", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--one", choices=("grace", "wise"))
    p.add_argument("--setting", type=json.loads)
    p.add_argument("--facts", type=int, default=20)
    a = p.parse_args()
    if a.one:
        text = json.dumps(run(a), indent=1, ensure_ascii=False)
        if a.out.is_dir():
            print(text)
        else:
            a.out.with_suffix(".tmp").write_text(text + "\n")
            a.out.with_suffix(".tmp").replace(a.out)
        return
    a.out.mkdir(parents=True, exist_ok=True)
    best = [r["setting"] for r in each(a, "grace", GRACE, 20)[:3]]
    grace = each(a, "grace", best, 100)
    best = [r["setting"] for r in each(a, "wise", WISE, 20)[:2]]
    often = {"save_freq": 50, "merge_freq": 100}  # its default is 500 and 1000
    wise = each(a, "wise", [{**s, **m} for s in best for m in ({}, often)], 100)
    for rows in (grace, wise):
        print(
            "CHOSEN", rows[0]["method"], rows[0]["setting"], round(rows[0]["score"], 4)
        )


if __name__ == "__main__":
    main()
