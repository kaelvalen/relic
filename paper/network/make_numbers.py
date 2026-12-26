"""Numbers and the figure of paper/network/main.tex, read from the exams' own result files.

Run from the repository root: .venv/bin/python paper/network/make_numbers.py

exam.json is entry 175, exam_176.json entry 177, exam_178*.json entry 179: each was pinned and run
once. Files named *_dev* are development readings. The namesake analysis was made afterwards.
"""

import json
import re
from collections import defaultdict
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

import numpy as np

from relic.metrics import word_hit
from relic.names import _tokens, normalize

HERE = Path(__file__).resolve().parent
READ = HERE.parents[1] / "weightsmith"
KINDS = ("edit", "paraphrase", "same_relation", "same_subject")
N = {}


def load(name):
    return json.loads((READ / f"{name}.json").read_text())


def put(name, value, digits=3):
    if not isinstance(value, str):  # half up, as in the record
        exact = Decimal(repr(round(float(value), 10)))
        value = str(exact.quantize(Decimal(1).scaleb(-digits), rounding=ROUND_HALF_UP))
    N[name] = value


def reading(name, r):
    put(name, r["mean"])
    put(f"{name}:low", r["lower"])


def words(name):
    return tuple(t for t, _, _ in _tokens(normalize(name)))


def namesakes(facts):
    """{fact: the facts whose subject is one word away from its own}."""
    alike, out = defaultdict(list), defaultdict(set)
    for i, f in enumerate(facts):
        t = words(f["subject"])
        for j in range(len(t) if len(t) > 1 else 0):
            alike[len(t), j, t[:j] + t[j + 1 :]].append(i)
    for group in alike.values():
        for i in group:
            out[i] |= {
                j for j in group if words(facts[j]["subject"]) != words(facts[i]["subject"])
            }
    return {i: js for i, js in out.items() if js}


def main():
    for size, row in load("exam")["on"].items() if "on" in load("exam") else ():
        for k in KINDS:
            reading(f"175:{size}:{k}", row[k])
    e = load("exam_176")
    for size, row in e["on"].items():
        for k in KINDS:
            reading(f"177:{size}:{k}", row[k])
    put("177:open:edit", e["on"]["4000"]["edit"]["own_part_open"], 4)
    put("177:open:paraphrase", e["on"]["4000"]["paraphrase"]["own_part_open"])
    put("177:base:edit", e["base_word_hit"]["edit"])
    put("177:back", e["removal"]["removed_back_to_base"]["mean"])
    put("177:kept", e["removal"]["remaining_unchanged"]["mean"])

    j, old = load("exam_178"), load("exam_178_old")
    for arm in ("joined", "network_alone"):
        for k in KINDS:
            reading(f"179:{arm}:{k}", j[arm][k])
    for k in KINDS:
        reading(f"179:old:{k}", old["old"][k])
    reading("179:gain", j["joined_minus_network"]["paraphrase"])
    for k in ("edit", "paraphrase"):
        put(f"179:update:{k}", j["update"][k]["new_said"]["mean"])
    put("179:back", j["removal"]["removed_back_to_base"]["mean"])
    put("179:kept", j["removal"]["remaining_unchanged"]["mean"])
    for r, c in j["write"]["rungs"].items():
        put(f"179:rung:{r}", str(c))
    put("179:seconds", j["write"]["seconds_median"], 2)
    put("179:old:seconds", old["write"]["seconds_median"], 2)

    d = load("progress_dev_exam_two_asked")
    for k in KINDS:
        reading(f"dev:{k}", d["joined"][k])
    q = load("key_questions_dev_two_asked")
    for name, k in (("q1", "question"), ("q2", "other question"), ("tr", "Turkish question")):
        put(f"dev:{name}", q[k]["says"]["mean"])
    new = load("noted_dev_two_asked")["a new name"]
    put("dev:new:holds", str(sum(new["holds"])))
    put("dev:new:all", str(len(new["holds"])))

    # where the answers are lost as parts are added: entry 177, read afterwards
    facts, said = load("exam_facts")["facts"], e["answers"]
    n, near = len(facts), namesakes(facts)
    is_near = np.array([i in near for i in range(n)])
    put("near:n", str(int(is_near.sum())))
    put("other:n", str(int((~is_near).sum())))
    miss = {
        s: np.array([not word_hit(said[s][n + i], f["answer"]) for i, f in enumerate(facts)])
        for s in ("1", "1000", "4000")
    }
    rng, curve = np.random.default_rng(0), {}
    for name, group in (("near", is_near), ("other", ~is_near)):
        curve[name] = [100 * m[group].mean() for m in miss.values()]
        for s, m in miss.items():
            put(f"{name}:{s}", 100 * m[group].mean(), 1)
        grown = 100 * (miss["4000"].astype(float) - miss["1"])[group]
        again = [grown[rng.integers(0, len(grown), len(grown))].mean() for _ in range(10_000)]
        put(f"{name}:growth", grown.mean(), 1)
        lo, hi = np.percentile(again, [2.5, 97.5])
        put(f"{name}:growth:ci", f"[{lo:.1f}, {hi:.1f}]")
    lost = np.where(miss["4000"] & ~miss["1"])[0]
    taken = [
        i
        for i in lost
        if any(word_hit(said["4000"][n + i], facts[j]["answer"]) for j in near.get(i, ()))
    ]
    put("lost", str(len(lost)))
    put("lost:near", str(int(is_near[lost].sum())))
    put("lost:taken", str(len(taken)))

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.family": "serif", "font.size": 8, "pdf.fonttype": 42})
    fig, ax = plt.subplots(figsize=(3.4, 1.9))
    for name, label, style in (
        ("near", "a namesake is stored", dict(color="#b3361e", marker="o")),
        ("other", "no namesake", dict(color="#33506b", marker="s", ls="--")),
    ):
        ax.plot([1, 1000, 4000], curve[name], ms=4, lw=1.4, label=label, **style)
        ax.annotate(
            f"{curve[name][-1]:.1f}", (4000, curve[name][-1]), (5, -3), textcoords="offset points"
        )
    ax.set(xlabel="parts in the model", ylabel="paraphrases missed (%)", ylim=(0, 12), xlim=(-80, 4500))
    ax.set_xticks([1, 1000, 2000, 3000, 4000])
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, loc="lower right")
    fig.tight_layout(pad=0.3)
    fig.savefig(HERE / "namesakes.pdf")

    used = set(re.findall(r"\\V\{([^}]+)\}", (HERE / "main.tex").read_text()))
    missing = sorted(used - N.keys())
    if missing:
        raise SystemExit(f"no reading for: {missing}")
    lines = ["% Written by make_numbers.py; do not edit.", r"\newcommand{\V}[1]{\csname v@#1\endcsname}"]
    lines += [rf"\expandafter\def\csname v@{k}\endcsname{{{N[k]}}}" for k in sorted(used)]
    (HERE / "numbers.tex").write_text("\n".join(lines) + "\n")
    print(len(used), "numbers;", {k: v for k, v in N.items() if k.startswith(("near", "other", "lost"))})


if __name__ == "__main__":
    main()
