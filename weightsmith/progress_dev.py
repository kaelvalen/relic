"""Development readings of entries 193 and 194: the two-layer network in the earlier exams.

    .venv/bin/python weightsmith/progress_dev.py exam [--dev]   # the 2000 facts of entry 178
    .venv/bin/python weightsmith/progress_dev.py fresh          # the CounterFact facts of entry 169
    .venv/bin/python weightsmith/progress_dev.py exam --mixed [--dev]  # entry 194
    .venv/bin/python weightsmith/progress_dev.py exam --network NAME [--dev]  # entry 195

In entry 193 the trained fallback goes to the same two layers; with --mixed it keeps its six,
and so it does with --network, which takes network-NAME.safetensors.
"""

import hashlib
import json
import sys
import time
from pathlib import Path

import exam
import exam_joined
import export
import numpy as np
import torch
from small_part_dev import SMALL

import relic.store
from relic.ledger import Ledger
from relic.metrics import word_hit

OLD = export.REPO / "results/live_learning/confirm"
EARLIER = {
    "28 layers, trained, router (E171)": "notless_eval_cf_fresh175.json",
    "6 layers, trained, router (E170)": "notless_eval_cf_fresh175_current_klod_a99_cetail.json",
}


def use(path: Path, layers: range) -> None:
    export.network_path = lambda: path
    exam_joined.NETWORK = hashlib.sha256(path.read_bytes()).hexdigest()
    relic.store.LAYERS = layers


def the_exam(dev: bool, mixed: bool, name: str | None) -> None:
    path = SMALL.with_name(f"network-{name}.safetensors") if name else SMALL
    use(path, range(20, 26) if mixed or name else range(20, 22))
    tail = "_" + name.replace("-", "_") if name else "_mixed" * mixed
    dest = export.HERE / f"progress_dev_exam{tail}{'_try' * dev}.json"
    assert dev or not dest.exists(), f"{dest} exists"
    if dev:
        facts, unrelated = exam.facts_of(True)
    else:
        drawn = json.loads((export.HERE / "joined_facts.json").read_text())
        facts, unrelated = drawn["facts"], drawn["unrelated"]
    start = time.time()

    def save(out, said):
        out["minutes"] = round((time.time() - start) / 60, 1)
        dest.write_text(
            json.dumps(out | {"answers": said}, ensure_ascii=False, indent=0)
        )

    out = exam_joined.joined(facts, unrelated, 30 if dev else 300, save)
    print(json.dumps(out, indent=1))


def fresh() -> None:
    """Only the facts named in none of the network's training rows; the earlier answers are reread."""
    pinned = json.loads((export.HERE / "pinned.json").read_text())["facts"]
    ids = [f["id"] for f in pinned if f["set"] == "fresh175"]
    from draws import fresh175_facts

    known = {f["id"]: f for f in fresh175_facts("counterfact")[0]}
    facts, said = [known[i] for i in ids], {}
    readings = ("edit", "paraphrase")
    asked = [f[k] for k in ("probe", "paraphrase") for f in facts]
    for name, file in EARLIER.items():
        rows = json.loads((OLD / file).read_text())["rows"]
        rows = {(r["reading"], r["id"]): r for r in rows}
        rows = [rows[k, i] for k in readings for i in ids]
        assert [r["q"] for r in rows] == asked
        assert [r["answer"] for r in rows[: len(ids)]] == [f["answer"] for f in facts]
        said[name] = [r["response"] for r in rows]
    writes = {}
    for name, path, layers in (
        ("RELIC, 6 layers", export.network_path(), range(20, 26)),
        ("RELIC, 2 layers", SMALL, range(20, 22)),
        ("RELIC, 2 layers, trained on 6", SMALL, range(20, 26)),
    ):
        relic.store.LAYERS = layers
        ledger = Ledger.default(network=path, device="cpu")
        own = ("id", "subject", "answer", "teach", "relation", "probe")
        writes[name] = exam_joined.write_all(
            ledger, [{k: f[k] for k in own} for f in facts]
        )
        with ledger.parts.on(ledger.packed, ledger._delta_digest):
            said[name] = ledger.store.answer_batch(
                asked, max_new_tokens=24, batch_size=exam.BATCH
            )
        del ledger
        torch.cuda.empty_cache()
    n, out, hit = len(facts), {"facts": len(facts), "write": writes}, {}
    for name, texts in said.items():
        for i, k in enumerate(readings):
            h = [word_hit(t, f["answer"]) for t, f in zip(texts[i * n :][:n], facts)]
            hit[name, k] = np.array(h, float)
        out[name] = {k: exam.reading(hit[name, k]) for k in readings}
    out["the last minus"] = {
        old: {k: exam.reading(hit[name, k] - hit[old, k]) for k in readings}
        for old in list(said)[:-1]
    }
    print(json.dumps(out, indent=1))
    dest = export.HERE / "progress_dev_fresh_mixed.json"
    dest.write_text(json.dumps(out | {"answers": said}, ensure_ascii=False, indent=0))


if __name__ == "__main__":
    if sys.argv[1] == "fresh":
        fresh()
    else:
        named = "--network" in sys.argv
        name = sys.argv[sys.argv.index("--network") + 1] if named else None
        the_exam("--dev" in sys.argv, "--mixed" in sys.argv, name)
