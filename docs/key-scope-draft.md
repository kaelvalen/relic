# The key and neighbouring relations: draft plan and rule (2026-12-29)

Draft. Nothing here is pinned, no code is changed and nothing was trained. When the author has settled the open points at the end it becomes entry 208, before any run.

## The defect

Entry 207: with a fact stored, a question about a neighbouring relation of the same subject opens its part on .678 of 500 questions. By the author's labels the stored answer is wrong for about .20 of them all. The key opens on 34 of the 43 near questions labelled "leak" and on 80 of the 86 labelled "legit".

## Why it happens

The key learns to stay shut from three kinds of question: CounterFact's own neighbours, a question of another relation about the same subject, and its own question about somebody else. The second kind has a gap. In entry 196 the unedited model was asked which relations it mixes up, and a question of one was never used against a fact of the other. That took out 223 of the 561 pairs of relations, among them occupation and place of birth, which nobody would mix up.

The near questions of entry 85, by whether their pair was taken out:

| | Questions | Own part opens |
|---|---|---|
| Pair taken out of training | 376 | 306 (.814) |
| Pair kept in training | 124 | 33 (.266) |

So the gap is most of it, but not all. Continent and country are a kept pair and still open on 24 of 43. A training fact gets one question of another relation, drawn evenly from all that are allowed, so it seldom meets a near one. And a few question forms fit several relations: "Where is {} situated?" is a form of continent, country and location.

## What changes

Only how the key is trained. The reader, the writers, the stored parts' weights, the key's shape and the layers stay as they are.

1. **A short table in place of the 223 pairs.** Every pair of relations is used to keep the key shut, except those in the table below, which stay out as today.
2. **One more question for each fact**, of a near relation of the same subject, to stay shut. Near are the pairs that were taken out until now and the groups of entry 85, without those in the table.
3. **Forms that fit several relations are not used against any of them**: the 19 that stand in the lists of two or more relations, and for facts about places every form that begins with "Where" or "From where".

The table, from the author's labels in entry 85 (fact, then question). "Left out" means that the key is taught nothing about the pair. Counted are the 184 near questions whose label is about the fact asked for, as in entry 207.

| Left out | Labels |
|---|---|
| original language and language of a work, both ways | 17 legit, 5 unsure |
| manufacturer and developer, both ways | 21 legit, 1 unsure |
| region and location, both ways | 13 legit, 2 leak |
| country of origin, then place of formation | 21 legit, 1 unsure |
| native language, then languages spoken | 7 legit |
| the other pairs of native, spoken and official language | 2 legit, 47 unsure |
| country, then region | 3 legit |
| occupation and field of work; employer and membership; occupation and office held; headquarters and location; headquarters and region | none, proposed |

What becomes a question to stay shut for, with labels: continent, then country (16 leak) or region (10 leak); place of formation, then country of origin (10 leak); country, then continent (4 leak, 2 legit); region, then country (1 leak).

Tried and dropped: letting the unedited Gemma decide for each question whether the stored answer fits. On 70 of the author's labels its yes or no does not separate legit from leak (area under the curve .43, .37 and .44 for three wordings).

## Run

The saved state of the present network holds the finished reader and writers, so `training/train.py` on a copy of it trains the key alone: 4,500 steps, 19 minutes last time, 7.2 GB. The result is a new file; `relic-gemma.safetensors` is not touched. First 450 steps, to see that the loss falls and that near training questions close.

Seed 0 decides. Seeds 1 and 2 are trained and reported, whatever they give.

## Reading

**First, on questions already read** (entries 85 and 136). These are development questions from now on: the table was made from their labels. If the key still opens on more than half of the 43 near questions labelled "leak", the trial ends there and the new questions stay unread.

**Then, once, on new questions.** 600 CounterFact facts whose subject is in none of our files (11,148 such subjects are left), all in one ledger, with one question each:

- 400 near: the groups of entry 85, and as pairs nobody has labelled headquarters and place of formation, and occupation and place of birth;
- 200 far.

The questions are written by the generator of entry 85, SmolLM3-3B, with its prompt. It took no part in the training questions, which Qwen wrote. The author labels 200 of the near ones, drawn at random, as legit, leak or unsure, **before any key is read on them**. So the labels do not depend on what a key opens, which they did in entry 88.

Old and new key are read on the same questions.

## Rule

The new key replaces the old one only if all of these hold:

1. near questions labelled leak: the own part opens on at most .30, and on fewer than with the old key (paired, one-sided 95 percent). Today .79 on the old questions;
2. near questions labelled legit: the own part opens on at least .70. Today .93. Without this line a key that shuts for everything would pass;
3. far questions: at most .02. Today .028 and .040;
4. the two English questions of entry 196, 823 facts: the own part opens on at least .95 in the mean. Today .973;
5. the 2,000 facts of entry 202 in a full ledger: edit at least .99, paraphrase at least .98, same subject unchanged at least .96, unrelated and all answers after removal 1.000.

If one fails, the old key stays, the failure is recorded and no line is moved.

Expected: 1 between .15 and .30; 2 near .85; 3 near .02; 4 near .96; 5 paraphrase .985 and same subject .97. Lines 1 and 4 are the uncertain ones: shutting for near questions can cost the fact's own.

## What a pass would and would not show

It would show that the key can learn which relation a question is about, among the 34 relations it was trained on. It says nothing about relations outside them. The share of near questions here is chosen by us, so neither .678 nor the new number is how often a user would meet the fault.

If it passes, stored ledgers need their keys written again from their texts, since the key changes on both sides, and the comparison with the rivals is read with the new key.

## Open, for the author

1. The table, above all its last row, which has no labels.
2. Line 2: is .70 right, or should the key rather shut when in doubt?
3. SmolLM3-3B is no longer on this machine and has to be downloaded again, about 6 GB.
4. 200 questions to label.
