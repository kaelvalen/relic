# Documentation map

| Document | What it is |
| :-- | :-- |
| [`LIVING_MODEL_CONFIRMATORY_PREREG.md`](LIVING_MODEL_CONFIRMATORY_PREREG.md) | The record: every experiment and decision since October 2026, with its prediction before and its result after |
| [`LIVING_MODEL_SLICE_PREREG.md`](LIVING_MODEL_SLICE_PREREG.md) | The exploratory record before it, closed |
| [`rivals-draft.md`](rivals-draft.md) | The plan for comparing RELIC with other methods, and the tuning of GRACE and WISE so far |
| [`demo-design.md`](demo-design.md) | The design of the walkthrough page in [`demo/`](../demo) |
| [`literature/`](literature) | The search for prior work of 2026-11-03 (report in Turkish) and its notes |
| [`../paper/findings/`](../paper/findings/README.md) | The findings chosen for the paper as CSV, each number with its entry. Not updated since 2026-12-15 |

In the record, start here for the current system, where a network writes the part and its key in one pass:
entries 174 to 179 (many parts at once, and the ledger on 2000 unseen facts), 181 to 183 (the move to one
architecture), 184 and 185 (which questions reach a fact, and an idea that failed), 201 and 202 (Gemma 2 2B in
place of Qwen), 204 and 205 (answers never seen in training), 207 and 208 (questions about a neighbouring
relation, and the key trained against them; 208 is open). Entries 149 to 152 closed an earlier hypernetwork, a different design.

## What moved

Plans, summaries and reviews of the earlier systems are in [`../archive/docs/`](../archive/docs). The entries are
not rewritten, so they still use the old paths:

| An entry says | Now |
| :-- | :-- |
| `docs/LIVING_MODEL_POSITIONING.md`, `..._REVIEW_2026-10-04.md`, `..._HYPERNETWORK_DESIGN.md`, `..._CONFIRMATORY_SUMMARY.md` | `archive/docs/`, same name |
| `CHANGES.md` | `archive/docs/CHANGES.md` |
| `experiments/sandbox/...` | `archive/sandbox/...` |

The programs before these (Stage 1, v3, PTM-CIL, the v1 record) are in the history at `894ad16^` under `archive/`.
