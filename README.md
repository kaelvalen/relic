# RELIC

<picture>
  <source media="(prefers-reduced-motion: reduce) and (prefers-color-scheme: dark)" srcset="assets/relic-logo-dark.svg">
  <source media="(prefers-reduced-motion: reduce)" srcset="assets/relic-logo-light.svg">
  <source media="(prefers-color-scheme: dark)" srcset="assets/relic-dark.gif">
  <img src="assets/relic-light.gif" width="478" alt="RELIC logo, animated. A single thread draws a speech bubble and runs on to spell relic, and a solid piece completes the sentence in the bubble. When the piece slides out, the bubble bursts and the thread falls into a tangle. When it slides back in, the thread forms the word and the bubble again.">
</picture>

[![ci](https://github.com/kaelvalen/relic/actions/workflows/ci.yml/badge.svg)](https://github.com/kaelvalen/relic/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)
![Pre-registered](https://img.shields.io/badge/experiments-pre--registered-6f42c1.svg)

**R**evocable **E**ntries for **L**anguage model **I**nsertions and **C**orrections.

RELIC gives a frozen language model a new fact without editing it and without putting text in its prompt. A second
network reads the fact once and writes two things: a small weight part that makes the model say it, and a key that
decides which questions switch the part on. Thousands of parts sit in one model. Take a part out and the model
answers as it did before the fact came in.

This is a graduation project in progress. It works today for facts of one sentence, asked with wordings like those
the network was trained on. [What it cannot do yet](#what-it-cannot-do-yet) is as much a part of the result.

## How it works

```mermaid
flowchart LR
    subgraph write [Writing a fact, once]
        T["The mother tongue of<br/>Danielle Darrieux is English"] --> N[Network, one pass]
        N --> P[Part and key]
        P --> C{Does the model now say it,<br/>and leave other prompts alone?}
        C -- yes --> L[(Ledger)]
        C -- no --> A[Train the part instead,<br/>keep the key]
        A --> L
    end
    subgraph ask [Asking]
        Q[Question] --> K{Does a key open?}
        K -- yes --> E[Model + that part]
        K -- no --> B[Model as it was]
    end
    L -.-> K
```

- **The model** is Qwen2.5-1.5B-Instruct and never changes.
- **The network** reads the model's own state of the text at layer 14 and writes a rank-2 change of `down_proj` in
  layers 20 and 21, stored in int8: 41,984 numbers, and a key of at most 2,451.
- **The key** reads the question inside the model, just before layer 20, and opens its part or adds exactly zero. No router and no
  second encoder stand in front of the model when it answers.
- **The ledger** checks every write, recognises an update of a stored fact, and can undo either. Its state hash is a
  function of what is stored, so a removal can be shown to be complete.

## Results

2000 facts in the model at once, none of them in the training facts:

| | RELIC | Unedited model |
| :-- | :-- | :-- |
| Says the fact on the sentence it was written with | 0.998 | 0.011 |
| Says it in another wording | 0.989 | 0.006 |
| Same subject, another fact: answer unchanged | 0.955 | |
| Same kind of fact, another subject: answer unchanged | 0.998 | |
| Unrelated questions: answer unchanged | 1.000 | |
| All facts removed: every answer is the unedited one | 1.000 | |

727 other facts, asked with real questions ([BMIKE-53](https://arxiv.org/abs/2406.17764)):

| | Says the fact |
| :-- | :-- |
| "Who produces the Infiniti QX?" | 0.982 |
| The same in another wording | 0.964 |
| The same in Turkish | 0.243 |

A fact takes about 50 KB and 0.09 s to write. The network wrote 1992 of the 2000 parts itself; the other 8 failed the
check and were trained, which takes about 2 s.

These are development readings: the facts had been read before with earlier networks, and most answers and wordings are
familiar from training with other subjects. The last exam on untouched facts was of an earlier network, which said 0.957 in
another wording ([entry 179](docs/LIVING_MODEL_CONFIRMATORY_PREREG.md)). Today's is described in entries 194 to 199, and
its own exam is still to come.

## What it cannot do yet

- **Answers it never saw in training**, not even one word of them: the network writes about 0.6, and 0.24 of names of six
  tokens or more. The check catches the rest and trains the part.
- **Questions in other languages** mostly do not reach their fact.
- **Only 34 kinds of fact** have been tested, such as birthplace, employer or language.
- **A part repeats its fact, it does not reason with it.** Questions one step beyond a fact got the right answer on
  0.08, read with an earlier network.
- One sentence at a time. Books and rules are the aim, not a result.
- One base model, one trained network, one seed. English.
- Several processes writing one ledger file are not coordinated.

The last readings on answers and on reasoning are development readings, not exams.

## Try it

[`demo/index.html`](demo/index.html) shows writing, asking and removal with recorded answers of the real model, misses
included. Open the file in a browser; it needs no GPU.

To run the system you need the trained network, `relic.safetensors` (31 MB, not published yet), the two sentence
encoders under `results/` that recognise updates, and a GPU with about 5 GB free.

```python
from relic.ledger import Ledger

ledger = Ledger.default(network="relic.safetensors")
ledger.write(
    {
        "id": "f1",
        "subject": "Danielle Darrieux",
        "probe": "The mother tongue of Danielle Darrieux is",
        "answer": "English",
        "teach": "The mother tongue of Danielle Darrieux is English",
    }
)
ledger.ask("The mother tongue of Danielle Darrieux is")  # the answer, and the entry it came from
ledger.revoke("f1")  # the model as it was
```

```bash
python -m demo.serve --network relic.safetensors   # the demo page on a live model, http://127.0.0.1:8017
python -m demo.record --network relic.safetensors  # record it again; stops if a removal is not exact
uv sync && python -m pytest                        # tests; no GPU or network file needed
```

## Where things are

| Folder | What is in it |
| :-- | :-- |
| [`relic/`](relic) | The system: `hypernetwork.py` writes and reads parts, `ledger.py` keeps them |
| [`weightsmith/`](weightsmith) | Training of the network, the exams and the development readings |
| [`docs/`](docs/README.md) | The record of every experiment, and a map of the rest |
| [`demo/`](demo) | The page, its recorder and its local server |
| [`paper/`](paper) | The paper's source. It still describes the earlier system |
| [`archive/`](archive/README.md) | The earlier systems, runnable, and their experiments |

## The record

Each experiment that counts is written into [the pre-registration](docs/LIVING_MODEL_CONFIRMATORY_PREREG.md) before it
runs, with its predictions and its decision rule, and tagged `prereg-ss*`. Failed predictions stay in it.

Until December 2026 RELIC trained every part and chose between them with a router. Entries 1 to 173 belong to that
system; [its README](archive/docs/README-router-system.md) has the results.

## Related work

Removable edits are not new. [SoLA](https://arxiv.org/abs/2603.11239) trains a LoRA for each edit and removes it by its key.
[Doc-to-LoRA](https://arxiv.org/abs/2602.15902) writes an adapter from a document in one pass and adds adapters up; its
sum, like ours without the keys, stops working after a few. RELIC writes the part and its key together, checks each write,
and keeps thousands in one model.

## Citation

```bibtex
@software{relic2026,
  author = {Hakbilen, Mehmet Arda},
  title  = {RELIC: Revocable Entries for Language Model Insertions and Corrections},
  url    = {https://github.com/kaelvalen/relic},
  year   = {2026}
}
```

## License

MIT, see [LICENSE](LICENSE).
