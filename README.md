# RELIC

<picture>
  <source media="(prefers-reduced-motion: reduce) and (prefers-color-scheme: dark)" srcset="assets/relic-logo-dark.svg">
  <source media="(prefers-reduced-motion: reduce)" srcset="assets/relic-logo-light.svg">
  <source media="(prefers-color-scheme: dark)" srcset="assets/relic-dark.gif">
  <img src="assets/relic-light.gif" width="478" alt="RELIC logo, animated. A single thread draws a speech bubble and runs on to spell relic, and an amber piece completes the sentence in the bubble. When the piece slides out, the bubble bursts and the thread winds into a tangled ball. When it slides back in, the thread forms the word and the bubble again.">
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
  layers 20 to 25, stored in int8: 125,952 numbers, and a key of at most 2,451.
- **The key** reads the question inside the model, just before layer 20, and opens its part or adds exactly zero. No router and no
  second encoder stand in front of the model when it answers.
- **The ledger** checks every write, recognises an update of a stored fact, and can undo either. Its state hash is a
  function of what is stored, so a removal can be shown to be complete.

## Results

2000 CounterFact facts whose subjects no run had used, all in the model at once
([entry 179](docs/LIVING_MODEL_CONFIRMATORY_PREREG.md), predictions and decision rule written before the run):

| | RELIC | Unedited model |
| :-- | :-- | :-- |
| Says the fact on the prompt it was written with | 0.995 | 0.011 |
| Says it on the dataset's other wording | 0.957 | 0.006 |
| Same relation, another subject: answer unchanged | 0.993 | |
| Same subject, another relation: answer unchanged | 0.964 | |
| Unrelated questions: answer unchanged | 1.000 | |
| 1000 facts removed: their answers are the unedited ones again | 0.987 | |
| All facts removed: every answer is the unedited one | 1.000 | |

A write takes 0.09 s in the median. The network wrote 1863 of the parts itself, 135 failed the check and were trained
(about 2 s), and 2 facts were refused. The first row is partly true by construction, since the check asks that prompt.
The unedited model's two numbers are from the 4000 facts of entry 177.

Read the second row with two facts in mind, both found after the exam. Nearly all of its wordings also occur in the
training texts with other subjects (entry 184), and 95% of its answers do. It measures new facts in familiar
wordings.

## What it cannot do yet

- **Most questions do not reach their fact.** Asked "Where does Spike Hughes originate from?", the key opened for
  0.32 of 96 facts, and for 0.12 with the network retrained on many answers. The part itself does hold the answer: switched on by hand, the
  retrained network's parts say it on every one of these questions, and on 0.91 of them in Turkish. The key was trained
  on unfinished sentences only (entry 184).
- **Answers never seen in training** were almost never written by the network of the exam (0.005). After training on
  many answers it writes about two thirds of them; the check catches the rest and trains the part.
- **A part repeats its fact, it does not reason with it.** Questions one step beyond a fact get the right answer on
  0.08.
- One sentence at a time. Books and rules are the aim, not a result.
- One base model, one trained network, one seed. English.
- Several processes writing one ledger file are not coordinated.

The last readings on answers and on reasoning are development readings, not exams.

## Try it

[`demo/index.html`](demo/index.html) shows writing, asking and removal with recorded answers of the real model, misses
included. Open the file in a browser; it needs no GPU.

To run the system you need the trained network, a file of 78 MB that is not published yet, the two sentence encoders
under `results/` that recognise updates, and a GPU with about 5 GB free.

```python
from relic.ledger import Ledger

ledger = Ledger.default(network="network.safetensors")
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
python -m demo.serve --network network.safetensors   # the demo page on a live model, http://127.0.0.1:8017
python -m demo.record --network network.safetensors  # record it again; stops if a removal is not exact
uv sync && python -m pytest                          # tests; no GPU or network file needed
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
