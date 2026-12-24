"""Doc-to-LoRA on the 43 real paragraphs of entry 189, each with its own adapter on.

Same environment as doc_to_lora.py:

    python weightsmith/doc_to_lora_text_dev.py CLONE TEXTS.json OUT.json

TEXTS.json: [{"context": ..., "questions": [...]}]. Arms: bare; the text in the prompt; own adapter.
Its base model is Gemma-2-2B, ours Qwen2.5-1.5B: each is read against its own text in the prompt.
"""

import json
import os
import sys
import time
from pathlib import Path


def main(repo: str, texts: str, out: str) -> None:
    import doc_to_lora as d

    d.BATCH = 16  # a paragraph in the prompt is longer than a fact
    items = json.loads(Path(texts).read_text())
    rows = [(i, q) for i, t in enumerate(items) for q in t["questions"]]
    n, dest = len(rows), Path(out).resolve()
    rows += rows[: -n % d.BANK]  # whole banks, as DocToLora.ask wants them
    sys.path.insert(0, str(Path(repo).resolve() / "src"))
    os.chdir(repo)
    model, start = d.DocToLora(), time.time()
    said = {"bare": [], "prompt": [], "own": []}
    for at in range(0, len(rows), d.BANK):
        bank = rows[at : at + d.BANK]
        asks = [q for _, q in bank]
        said["bare"] += model.ask(asks, 0)
        said["prompt"] += model.ask(
            [f"{items[i]['context']}\n\n{q}" for i, q in bank], 0
        )
        held = sorted({i for i, _ in bank})
        ms = model.write([items[i]["context"] for i in held])
        where = [held.index(i) for i, _ in bank]
        model.a, model.b = model.a[where], model.b[where]
        if at == 0:
            model.check()
        said["own"] += model.ask(asks, 1)
        print(f"{at + d.BANK} asked, {ms:.0f} ms a write, {time.time() - start:.0f} s", flush=True)  # fmt: skip
    dest.write_text(json.dumps({k: v[:n] for k, v in said.items()}, ensure_ascii=False))
    print("ALLDONE")


if __name__ == "__main__":
    main(*sys.argv[1:])
