# Archive

Everything here was written for earlier versions of RELIC: mostly the runs behind entries 1 to 173 of the
[pre-registration](../docs/LIVING_MODEL_CONFIRMATORY_PREREG.md). It is kept, not maintained. Entry 181 there
says why, and what had to stay the same.

The folder was called `experiments/`. Where an entry or a tag says `experiments/sandbox/...`, look in
`archive/sandbox/...`. The code of a pinned entry is at its tag, `prereg-ss*`.

[`sandbox/live_learning/`](sandbox/live_learning/README.md) has `text/`, `confirm/` and `vlm/`, and its own
README and STATE.

| Folder | What it is |
| :-- | :-- |
| `relic/` | The package as it was at the tag `router-system`: trained parts, the routers, the verifiers |
| `tests/` | Its tests |
| `weightsmith/` | Three readings that compare the network with the router, and the graph of the trained entry |
| `demo/hybrid.py` | The demo's experimental router. It needs the demo of that time; use the tag |
| `docs/` | Plans, reviews, and [the README of that system](docs/README-router-system.md) |

These scripts need the `relic` in this folder, not the one at the root:

```bash
PYTHONPATH=archive .venv/bin/python archive/sandbox/live_learning/confirm/<script>.py
.venv/bin/python -m pytest -o pythonpath=archive archive/tests
```

The runners before these (Stage 1, v3, PTM-CIL, recipes) were removed from the working tree in commit
`894ad16`; they are in the history at `894ad16^`, there also under `archive/experiments/`.
