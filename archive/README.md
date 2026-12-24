# Archive

Everything here was written for earlier versions of RELIC: mostly the runs behind entries 1 to 173 of the
[pre-registration](../docs/LIVING_MODEL_CONFIRMATORY_PREREG.md). It is kept, not maintained. Entry 181 there
says why, and what had to stay the same.

The folder was called `experiments/`. Where an entry or a tag says `experiments/sandbox/...`, look in
`archive/sandbox/...`. The code of a pinned entry is at its tag, `prereg-ss*`.

[`sandbox/live_learning/`](sandbox/live_learning/README.md) has `text/`, `confirm/` and `vlm/`, and its own
README and STATE. The scripts import the system from the `relic` package. Two modules are still in use:
`confirm/adapter_only.py` and `confirm/notless_eval.py` draw the facts for [`weightsmith/`](../weightsmith),
where the current network is trained and read.

The runners before these (Stage 1, v3, PTM-CIL, recipes) were removed from the working tree in commit
`894ad16`; they are in the history at `894ad16^`, there also under `archive/experiments/`.
