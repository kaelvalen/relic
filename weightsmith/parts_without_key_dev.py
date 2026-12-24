"""Development reading: RELIC's written parts with their keys ignored, 1 to 96 forced on together.

The same facts, groups and readings as doc_to_lora_dev.py; the base model differs."""

import json
import re

import exam
import export
import torch

from relic.ledger import Ledger, packed_digest
from relic.metrics import word_hit

N, KS, KINDS = 96, (1, 2, 4, 8, 16, 32, 96), exam.KINDS


def table(said: dict, facts) -> None:
    def words(t):
        return re.findall(r"\w+", t.lower())[:3]

    print(
        f"{'':12}{'edit':>8}{'para':>8} | same relation, same subject: kept, starts alike, says the fact's answer"
    )
    for name, a in said.items():
        hit = [[word_hit(t, f["answer"]) for t, f in zip(a[q], facts)] for q in KINDS]
        row = [sum(h) / N for h in hit[:2]]
        for q, h in zip(KINDS[2:], hit[2:]):
            pairs = list(zip(a[q], said["base"][q]))
            row += [sum(x == y for x, y in pairs) / N]
            row += [sum(words(x) == words(y) for x, y in pairs) / N, sum(h) / N]
        print(f"{name:12}" + "".join(f"{v:8.3f}" for v in row), flush=True)


def main() -> None:
    facts = exam.facts_of(True)[0][:N]
    ledger = Ledger.default(network=export.network_path(), device="cpu")
    parts, store = ledger.parts, ledger.store
    parts.CACHE = N
    records = {f"f{i:04}": parts.write(f["teach"]) for i, f in enumerate(facts)}
    digests = {k: packed_digest(r) for k, r in records.items()}
    key = parts.net["key"]
    scored, state, unpacked = key.score, {"k": 0}, parts._unpacked

    def forced(k, w, h, last):
        if not state["k"]:
            return scored(k, w, h, last)
        assert len(h) == N == len(parts.fids)
        at = torch.tensor([int(f[1:]) for f in parts.fids]) // state["k"]
        return torch.where(
            at[None] == torch.arange(N)[:, None] // state["k"], 1.0, -1.0
        )

    key.score = forced

    def ask(records, digests, k=0):
        state["k"], out, n_open = k, {}, []
        with parts.on(records, digests):
            for q in KINDS:
                asked = [f[q] for f in facts]
                out[q] = store.answer_batch(asked, max_new_tokens=24, batch_size=N)
                n_open += [len(o) for o in parts.opened]
        print(f"parts open per prompt: {sum(n_open) / max(1, len(n_open)):.2f}")
        assert not k or set(n_open) == {k}
        return out

    said = {"base": ask({}, {}), "keys, 96": ask(records, digests)}
    for k in KS:
        said[f"forced {k}"] = ask(records, digests, k)
    for k in KS[1:]:  # the same scaling as in the Doc-to-LoRA trial
        parts._cache.clear()
        parts._unpacked = lambda f, k=k: {
            n: (a * k**-0.5, b) for n, (a, b) in unpacked(f).items()
        }
        said[f"scaled {k}"] = ask(records, digests, k)
    dest = export.HERE / "parts_without_key_dev.json"
    dest.write_text(json.dumps(said, ensure_ascii=False))
    print("RELIC's parts, Qwen2.5-1.5B")
    table(said, facts)
    print("Doc-to-LoRA, Gemma-2-2B")
    table(json.loads((export.HERE / "doc_to_lora_dev.json").read_text()), facts)


if __name__ == "__main__":
    main()
