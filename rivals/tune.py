"""Tune WISE on Gemma 2 2B, second and last round, and read RELIC beside it.

    gpu rivals/tune.py --easyedit CLONE --out DIR           # the round; goes on after a stop
    gpu rivals/tune.py --easyedit CLONE --out DIR --one grace --setting '{"layer": 25}' --facts 2
    python rivals/tune.py --network relic-gemma.safetensors --out DIR/relic.json --one relic --facts 100

CLONE is github.com/zjunlp/EasyEdit at 872503e with rivals/easyedit.patch, in an environment of its
own. Facts are written one after the other into the same model, then all are asked. Each setting is
written on 20 facts and asked at every threshold of the gate; the best two are written again on 100
other facts, where the setting and its threshold are chosen. RELIC is read on the same 100. Each
setting runs in a process of its own and leaves one file. The first round, of GRACE and WISE, is
this file at commit 2138925 with the patch of that commit.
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
PICK, COMPARE = (1880, 20), (1780, 100)  # facts of data/dev_facts.json: first, how many
MARGINS = (
    {"edit_lr": 1.0, "n_iter": 70, "beta": 20.0},  # EasyEdit's for most models
    {"edit_lr": 0.9, "n_iter": 30, "beta": 10.0},  # and for Llama 3.1
)
# how the side memory is split, by the number of edits n: as its authors do for 1000 (a copy at
# n/2, the two merged at n), or a copy every 20 edits and none merged
SPLITS = ("merge", "copies")
WISE = [
    {"layer": n, "split": split, **m}
    for n in (19, 21, 23)
    for split in SPLITS
    for m in MARGINS
]
GATE = (0.88, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3)  # act_ratio; it is not used while writing


def repeats(answer: str) -> bool:
    """A word of three letters or more said three times within 24 tokens."""
    words = re.findall(r"\w{3,}", answer.lower())
    return any(words.count(w) >= 3 for w in set(words) - {"the", "and"})


def score(r: dict) -> float:
    return (r["edit"] + r["paraphrase"] + sum(r[k] for k in KEPT) / 3) / 3


def measure(facts: list[dict], plain: dict, said: dict) -> dict:
    from relic.metrics import word_hit

    out, n = {}, len(facts)
    for k in ("edit", "paraphrase"):
        hits = [word_hit(x, f["answer"]) for x, f in zip(said[k], facts)]
        loops = [repeats(x) for x in said[k]]
        out[k] = sum(h and not r for h, r in zip(hits, loops)) / n
        out[f"{k}, repeated"] = sum(h and r for h, r in zip(hits, loops)) / n
    for k in KEPT:
        out[k] = sum(x == y for x, y in zip(plain[k], said[k])) / n
    out["leaks"] = sum(
        word_hit(y, f["answer"]) and not word_hit(x, f["answer"])
        for k in KEPT[:2]
        for x, y, f in zip(plain[k], said[k], facts)
    )
    return out | {"score": score(out)}


def questions(a) -> tuple[list[dict], dict]:
    dev = json.loads((RELIC / "data/dev_facts.json").read_text())
    facts = dev["facts"][a.first :][: a.facts]
    asked = {k: [f[k] for f in facts] for k in ("edit", "paraphrase", *KEPT[:2])}
    return facts, asked | {"unrelated": dev["unrelated"][a.first - 1000 :][: a.facts]}


def read_relic(a) -> dict:
    """RELIC, with its check and its fallback, on the same facts and questions."""
    sys.path[:0] = [str(RELIC)]
    from relic.ledger import Ledger

    facts, asked = questions(a)
    ledger = Ledger.default(network=a.network, device="cpu")

    def ask(prompts):  # one at a time, as WISE is asked
        return [ledger.store.answer(p, 24) for p in prompts]

    plain = {k: ask(asked[k]) for k in KEPT}
    events = [
        ledger.write({**f, "id": f"f{i:03}", "probe": f["edit"]})
        for i, f in enumerate(facts)
    ]
    with ledger.parts.on(ledger.packed, ledger._delta_digest):
        said = {k: ask(v) for k, v in asked.items()}
    out = {"method": "relic", "facts": len(facts), "first": a.first}
    out["written by"] = [e.get("rung", e["action"]) for e in events]
    out["seconds a fact"] = sorted(e["seconds"] for e in events)[len(events) // 2]
    return out | measure(facts, plain, said) | {"said": said}


def run(a) -> dict:
    """One setting: write the facts, ask everything."""
    sys.path[:0] = [str(a.easyedit), str(RELIC)]
    import numpy as np
    import torch
    from easyeditor import GraceHyperParams, WISEHyperParams
    from easyeditor.models.grace.grace_main import apply_grace_to_model
    from easyeditor.models.wise.wise_main import apply_wise_to_model

    from relic.model import GEMMA2_CHAT, chat_batch, load_model

    torch.manual_seed(0)
    np.random.seed(0)
    facts, asked = questions(a)
    locs = json.loads((RELIC / "data/dev_new_kinds.json").read_text())[a.first - 1500 :]
    locs = [q for q in locs if q["loc"] not in asked["unrelated"]]  # not asked later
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

    if (
        a.one == "wise"
    ):  # its gate reads the whole text at every token, as in the authors' test
        model.generation_config.use_cache = False
    plain = {k: ask(asked[k]) for k in KEPT}

    s = dict(a.setting)
    layer = f"model.layers[{s.pop('layer')}].mlp.down_proj.weight"
    cls = GraceHyperParams if a.one == "grace" else WISEHyperParams
    h = cls.from_hparams(str(a.easyedit / f"hparams/{a.one.upper()}/llama3.2-3b.yaml"))
    s |= {"model_name": MODEL, "device": 0, "inner_params": [layer]}
    s |= {"use_chat_template": True, "sequential_edit": True}
    if split := s.pop("split", None):
        n = len(facts)
        s |= {"save_freq": n // 2, "merge_freq": n // 2 * 2} if split == "merge" else {}
        s |= {"save_freq": 20, "merge_freq": 1000} if split == "copies" else {}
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
    out = {"method": a.one, "setting": a.setting, "facts": len(facts), "first": a.first}
    out |= {
        "did not fit": failed,
        "seconds a fact": round(float(np.median(seconds)), 2),
    }
    out["peak_gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 2)
    if a.one == "grace":
        said = {k: ask(v) for k, v in asked.items()}
        return out | measure(facts, plain, said) | {"said": said}

    (gate,) = (m for m in model.modules() if type(m).__name__ == "WISEAdapter")
    known = {}  # prompt: [(the act_ratios above lo and up to hi give this answer)]

    def ask_at(ratio, prompt):
        for lo, hi, answer in known.get(prompt, ()):
            if lo < ratio <= hi:
                return answer
        gate.config.act_ratio = ratio
        gate.ratios.clear()
        (answer,) = ask([prompt])
        shut = [x for x in gate.ratios if x < ratio]
        opened = [x for x in gate.ratios if x >= ratio]
        span = max(shut, default=0.0), min(opened, default=float("inf"))
        known.setdefault(prompt, []).append((*span, answer))
        return answer

    out["gate"] = {}
    for ratio in GATE:
        said = {k: [ask_at(ratio, p) for p in v] for k, v in asked.items()}
        out["gate"][str(ratio)] = measure(facts, plain, said) | {"said": said}
    return out


def best(row: dict) -> tuple[float, float]:
    """The score at the best threshold, and that threshold; the higher one on a tie."""
    return max((g["score"], float(ratio)) for ratio, g in row["gate"].items())


def each(a, settings: list[dict], part: tuple[int, int]) -> list[dict]:
    """One process and one file for each setting, best first."""
    rows, (first, facts) = [], part
    for s in settings:
        name = f"wise2-{facts}-" + "-".join(f"{k}{v}" for k, v in s.items())
        path = a.out / f"{name}.json"
        if not path.exists():
            args = [
                "--easyedit",
                a.easyedit,
                "--out",
                path,
                "--one",
                "wise",
                "--first",
                first,
            ]
            args += ["--setting", json.dumps(s), "--facts", facts]
            with (a.out / f"{name}.log").open("w") as log:
                cmd = [sys.executable, "-W", "ignore", __file__, *map(str, args)]
                code = subprocess.run(cmd, stdout=log, stderr=log).returncode
            if code:
                print(f"{name}: FAILED, exit {code}", flush=True)
                continue
        r = json.loads(path.read_text())
        rows.append(r)
        for ratio, g in r["gate"].items():
            print(name, ratio, {k: v for k, v in g.items() if k != "said"}, flush=True)
    return sorted(rows, key=lambda r: -best(r)[0])


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--easyedit", type=Path)
    p.add_argument("--network", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--one", choices=("grace", "wise", "relic"))
    p.add_argument("--setting", type=json.loads)
    p.add_argument("--facts", type=int, default=20)
    p.add_argument("--first", type=int, default=COMPARE[0])
    a = p.parse_args()
    if a.one:
        read = read_relic if a.one == "relic" else run
        text = json.dumps(read(a), indent=1, ensure_ascii=False)
        a.out.with_suffix(".tmp").write_text(text + "\n")
        a.out.with_suffix(".tmp").replace(a.out)
        return
    a.out.mkdir(parents=True, exist_ok=True)
    two = [r["setting"] for r in each(a, WISE, PICK)[:2]]
    for r in each(a, two, COMPARE):
        print("ON 100", r["setting"], "score and threshold", best(r))


if __name__ == "__main__":
    main()
