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

- **The model** is Gemma 2 2B (`google/gemma-2-2b-it`) and never changes.
- **The network** reads the model's own state of the text at layer 10 and writes a rank-2 change of `down_proj` in
  layers 14 and 15, stored in int8: 46,080 numbers, and a key of at most 2,451.
- **The key** reads the question inside the model, just before layer 14, and opens its part or adds exactly zero. If a
  question opens several, only the part with the highest score acts. No router and no second encoder stand in front of
  the model when it answers.
- **The ledger** checks every write, recognises an update of a stored fact, and can undo either. Its state hash is a
  function of what is stored, so a removal can be shown to be complete.

## Results

These are development readings, not an exam. The facts were not in training, but they were used while RELIC was being
built, and most answers and wordings are familiar from training with other subjects. The exam on untouched facts has not
been taken.

2000 facts in the model at once, each written through the ledger with its check
([entries 202 and 205](docs/LIVING_MODEL_CONFIRMATORY_PREREG.md)):

| | RELIC | Unedited Gemma | Questions |
| :-- | :-- | :-- | :-- |
| Says the fact on the sentence it was written with | 1.000 | 0.012 | 2000 |
| Says it in another wording | 0.990 | 0.008 | 2000 |
| Same subject, another fact: answer unchanged | 0.960 | | 500 |
| Same kind of fact, another subject: answer unchanged | 0.994 | | 500 |
| Unrelated questions: answer unchanged | 1.000 | | 500 |
| All facts removed: every answer is the unedited one | 1.000 | | 2000 |

The third line holds for the questions this data pairs with a fact, which are mostly about something quite different.
Questions about a neighbouring relation are the weak side, see [below](#what-it-cannot-do-yet).

The first line is 1.000 partly by construction: a part is stored only if the model says the fact on that sentence. The
other wording is the reading to look at.

823 other facts, asked with real questions ([BMIKE-53](https://arxiv.org/abs/2406.17764), entry 204). Here the parts were
on as the network wrote them, without the ledger's check:

| | Says the fact |
| :-- | :-- |
| "Who produces the Infiniti QX?" | 0.979 |
| The same in another wording | 0.968 |
| The same in Turkish, which was never trained | 0.680 |

Networks trained with two other seeds differ from these three by at most 0.02 (entry 201, when all
the parts a question opened still added up).

A fact takes about 57 KB and 0.11 s to write. The network wrote 1998 of the 2000 parts itself; the other 2 failed the
check and were trained, which takes about 5 s. The answers of these facts are mostly familiar from training.
With new answers about half of the parts have to be trained, and another wording gets the fact right less often: 0.885
when the new answer is of the usual kind, 0.823 when it is a random name (192 facts each, entry 205). The wordings of this
test often begin with an unrelated sentence, and a trained part has seen its question that way.

The numbers come from [`training/results/`](training/results): `seed0.205.ledger*.json`, `seed0.top1.read.json`
and `seed0.measure.json`. Until 26 December 2026 RELIC ran on Qwen2.5-1.5B; those readings are entries 174 to 199. The last
exam on untouched facts was of an earlier Qwen network, which said 0.957 in another wording (entry 179).

## What it cannot do yet

- **Answers it never saw in training**: the network's part says about half of them, 0.51 of new names and 0.52 of new
  answers of a known kind, read with the part forced on (entry 201). The check catches the rest and trains the part, but a
  trained part answers another wording only 0.79 to 0.87 of the time (entry 205). Of
  names of six tokens or more it was 0.24, measured with Qwen.
- **Questions about a neighbouring relation** often open the part too: with a continent stored, a question about the
  country could get the continent. The part opened on about two thirds of such questions; by the author's labels the
  stored answer was wrong for about a fifth of them all (entry 207). The cause was found in what the key was trained on.
  A key trained against it is being tested by the rule of entry 208 and is not in use.
- **Questions in other languages** often do not reach their fact: about a third of the Turkish ones. No other language has
  been read on Gemma.
- **Only 34 kinds of fact** have been tested, such as birthplace, employer or language.
- **A part repeats its fact, it does not reason with it.** Questions one step beyond a fact got the right answer on
  0.08, measured with an earlier Qwen network and not on Gemma.
- One sentence at a time. Books and rules are the aim, not a result.
- One base model at a time. The ledger has been read with one of the three trained networks. Trained in English.
- Several processes writing one ledger file are not coordinated.

All of these are development readings too.

## Try it

[`demo/index.html`](demo/index.html) shows writing, asking and removal with recorded answers of the real model, misses
included. Open the file in a browser; it needs no GPU.

To run the system you need:

- the trained network, `relic-gemma.safetensors` (35 MB, not published yet), and the two sentence encoders under
  `results/` that recognise updates;
- Gemma 2 2B from Hugging Face. It is behind a licence: accept Google's terms on
  [its page](https://huggingface.co/google/gemma-2-2b-it) with your account, then log in with `hf auth login`;
- a GPU with about 6 GB free, and 8 GB if a part has to be trained (peaks of 5.3 and 7.5 GB, the second with
  the longest fact read so far; a much longer one may not fit).

```python
from relic.ledger import Ledger

ledger = Ledger.default(network="relic-gemma.safetensors")  # the file names its model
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
python -m demo.serve --network relic-gemma.safetensors   # the demo page on a live model, http://127.0.0.1:8017
python -m demo.record --network relic-gemma.safetensors  # record it again; stops if a removal is not exact
uv sync && python -m pytest                              # tests; no GPU or network file needed
```

## Where things are

| Folder | What is in it |
| :-- | :-- |
| [`relic/`](relic) | The system: `hypernetwork.py` writes and reads parts, `ledger.py` keeps them |
| [`training/`](training) | Training of the network in one script, the readings on Gemma and their results |
| [`rivals/`](rivals) | GRACE and WISE tuned on the same model, for a comparison that [is not finished](docs/rivals-draft.md) |
| [`data/`](data/README.md) | The fixed training, development and exam sets |
| [`weightsmith/`](weightsmith) | The networks for Qwen, their exams and development readings |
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
