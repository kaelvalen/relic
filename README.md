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
  layers 20 and 21, stored in int8: 41,984 numbers, and a key of at most 2,451. That is about 50 KB a fact. A part
  that has to be trained instead covers layers 20 to 25 and takes about 147 KB.
- **The key** reads the question inside the model, just before layer 20, and opens its part or adds exactly zero. No router and no
  second encoder stand in front of the model when it answers.
- **The ledger** checks every write, recognises an update of a stored fact, and can undo either. Its state hash is a
  function of what is stored, so a removal can be shown to be complete.

## Results

2000 CounterFact facts, all in the model at once. No subject and no prompt of theirs is in the training facts.

| | RELIC | Network of the exam | Unedited model |
| :-- | :-- | :-- | :-- |
| Says the fact on the prompt it was written with | 0.998 | 0.995 | 0.011 |
| Says it on the dataset's other wording | 0.989 | 0.957 | 0.006 |
| Same relation, another subject: answer unchanged | 0.998 | 0.993 | |
| Same subject, another relation: answer unchanged | 0.955 | 0.964 | |
| Unrelated questions: answer unchanged | 1.000 | 1.000 | |
| 1000 facts removed: their answers are the unedited ones again | 0.998 | 0.987 | |
| All facts removed: every answer is the unedited one | 1.000 | 1.000 | |
| Written by the network, trained, refused | 1994, 6, 0 | 1863, 135, 2 | |
| Size of a part with its key | 50 KB | 147 KB | |

The second column is the exam ([entry 179](docs/LIVING_MODEL_CONFIRMATORY_PREREG.md)): predictions and decision rule
written before the run, on facts no run had used. The first is today's network on the same facts (entry 196). Its rule
was also written before the run, but these facts had been read by then, so it is a development reading. An exam on
untouched facts is still to come.

A write takes 0.09 s in the median, and about 2 s when a part is trained. The first row is partly true by construction,
since the check asks that prompt. The unedited model's two numbers are from the 4000 facts of entry 177.

Nearly all of the other wordings also occur in the training texts with other subjects (entry 184), and 95% of the
answers do. The second row measures new facts in familiar wordings.

Asked with real questions, 727 other facts whose subjects are not in the training facts, all present
([BMIKE-53](https://arxiv.org/abs/2406.17764), entry 196):

| | The fact's part switches on | The answer is said |
| :-- | :-- | :-- |
| "Who produces the Infiniti QX?" | 0.986 | 0.979 |
| The same, in another wording | 0.963 | 0.963 |
| The same, in Turkish | 0.250 | 0.237 |
| The same subject, a question about something else | 0.033 | |
| A question about somebody else | 0.001 | |

The key learned from questions the unedited model wrote itself. Before that it opened for 0.120 and 0.040 of the English
ones. Of those in a form it was not trained on, 0.982 and 0.955 open.

## What it cannot do yet

- **Questions in other languages** mostly do not reach their fact: 0.25 in Turkish. The part itself does hold the answer;
  switched on by hand, it said it on 0.98 of 96 Turkish questions (entry 195).
- **Only the 34 kinds of fact in its training** have been tested, such as birthplace, employer or language.
- **Now and then it repeats the question** instead of answering it: "Noted: Who is the director of ...". 2 of 1454 questions,
  and one of the three facts in the demo.
- **A third of the answers it never saw** in training, not even one word of them, the network cannot write: it says
  0.66 of them, and 0.21 of names of six tokens or more. The check catches the rest and trains the part.
- **A part repeats its fact, it does not reason with it.** Questions one step beyond a fact got the right answer on
  0.08, with an earlier network of six layers.
- One sentence at a time. Books and rules are the aim, not a result.
- One base model, one trained network, one seed. English.
- Several processes writing one ledger file are not coordinated.

The last readings on answers and on reasoning are development readings, not exams.

## Try it

[`demo/index.html`](demo/index.html) shows writing, asking and removal with recorded answers of the real model, misses
included. Open the file in a browser; it needs no GPU.

To run the system you need the trained network, `network-two-questions.safetensors`, a file of 31 MB that is not published yet, the two sentence encoders
under `results/` that recognise updates, and a GPU with about 5 GB free.

```python
from relic.ledger import Ledger

ledger = Ledger.default(network="network-two-questions.safetensors")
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
python -m demo.serve --network network-two-questions.safetensors   # the demo page on a live model, http://127.0.0.1:8017
python -m demo.record --network network-two-questions.safetensors  # record it again; stops if a removal is not exact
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
