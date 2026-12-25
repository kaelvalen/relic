# Data

Fixed on 2026-12-25. `python data/get.py` fetches the raw files and checks everything here against
`pins.json`; `tests/test_data.py` checks that no exam subject is in another set.

| File | What is in it | May be read |
| :-- | :-- | :-- |
| `train.json` | 4000 CounterFact facts the network is trained on | freely |
| `dev_facts.json` | 2000 CounterFact facts, 1000 unrelated questions | freely |
| `dev_questions.json` | 823 BMIKE-53 facts with English and Turkish questions | freely |
| `dev_new_kinds.json` | 1000 zsRE questions, outside the 34 CounterFact relations' wording | freely |
| `exam_facts.json` | 1000 CounterFact facts, 1000 unrelated questions | once, for the paper |
| `exam_new_kinds.json` | 290 zsRE facts of BMIKE-53, English and Turkish | once, for the paper |
| `spare.json` | 578 CounterFact facts and 3336 zsRE questions, untouched | only if an exam is spoiled |

Two limits to state next to any result. `exam_facts.json` has the relations of the training facts, and only
45 of its 1000 answers were never the answer of a training fact, so it measures new subjects, not new answers.
New answers and new kinds of question are measured by `exam_new_kinds.json`.

`freeze.py` is how the sets were made. It is kept to be read; the files are what counts.
