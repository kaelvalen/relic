# Rivals on the same Gemma: draft plan (2026-12-26)

Draft. Nothing here is pinned; only the ports were tried, on 2 or 3 single facts each (below). The author decides the open points at the end; then it becomes an entry of the preregistration, before the first reading.

## The question

One frozen Gemma 2 2B is given many one-sentence facts. For each system: does it say them, also in other words; does it leave everything else alone; can one fact be taken out again; and what does a fact cost?

## Who is compared

| System | Why it is here | Code | What is known about it on Gemma 2 2B |
|---|---|---|---|
| Doc-to-LoRA | closest: a trained network writes the adapter in one pass | official, weights for this very model | ran here on 96 facts: 0.833 edit alone, 0.115 with 32 adapters summed |
| GRACE | a codebook with a radius; one entry per fact, so it can be removed | EasyEdit | no settings for Gemma; to be ported and tuned |
| WISE | side memory with a gate, made for long runs of edits | EasyEdit | no settings for Gemma; to be ported and tuned |
| MEMIT | the standard for writing many facts into the weights at once | EasyEdit | no settings for Gemma; writes single facts here |
| Trained parts only | RELIC without its writer: every part trained, the same keys | ours | shows what the network itself is worth |
| Unedited Gemma | floor | | |

Left out, with the reason to be written in the paper:

- ROME is made for one fact at a time; MEMIT is its version for many.
- AlphaEdit was tried on Gemma 2 2B by others and failed: CounterFact efficacy 45.25, zsRE accuracy from 10.85 to 0.43 (arXiv 2606.26783, a preprint). They suspect the norm that Gemma 2 puts after the MLP. MEMIT solves for its update in a similar way, but it did write two single facts here. If it falls with many facts, this must be reported beside it.
- SoLA (arXiv 2603.11239) and NeuralDB (arXiv 2507.18028): no public code found on 2026-12-26. They are the closest in idea and stay in the related work. Before the paper: look again, and write to the authors.

## What makes it fair

1. Same model and revision, same facts in the same order, same chat format and system prompt when asked, greedy answers of 24 tokens, one scoring function (`relic.metrics.word_hit`).
2. A rival may be given a fact in the form its authors use, or in the chat format, whichever is better in tuning. On Qwen, GRACE said 1.000 on raw prompts and 0.025 under the chat format (entry 54), so this choice decides the result.
3. Every rival is tuned: layer, steps, learning rate, and radius or gate, at most 12 settings each, on 100 development facts that are not read afterwards. The settings and all tuning results are published.
4. Before tuning, each port must do on one single fact what its authors claim. If it does not, the port is wrong, and no number from it is used.
5. Official code, at a fixed commit. Every line changed for Gemma is listed.
6. What each system was trained on is stated. RELIC's network and Doc-to-LoRA learned from other data beforehand; GRACE, WISE and MEMIT did not. RELIC's writers and key took 69 and 19 minutes once, on 4,000 CounterFact facts, and its facts here come from the same source.

## The ports, tried on 2026-12-26

EasyEdit at 872503e, outside this repository in `~/relic-rivals`. Each fact was a training fact of RELIC, written alone into a fresh model, and the model came back exactly afterwards. Nothing was tuned; these are checks of the ports and not a comparison.

| Method | Says the fact on its own sentence | Another wording | 4 unrelated answers kept | Seconds a fact | Peak |
|---|---|---|---|---|---|
| GRACE, layer 25, chat format | 3 of 3 | 0 of 3 | all | 4 | 5.4 GB |
| WISE, layer 21, chat format | 2 of 2 | 2 of 2 | 3 and 4 | 16 | 7.2 GB |
| MEMIT, layers 4 to 8, raw format | 2 of 2 | 0 of 2 | all | 16 | 6.5 GB |

All were asked in the chat format. What had to change or be known:

- GRACE works only in the format it was written in: 0 of 3 under chat when written raw. So it is written in the chat format.
- WISE at the last layer, as in EasyEdit's settings for Llama 3.2, answered "Russian Russian Russian" and changed unrelated answers. Three things were changed: an earlier layer, an end of turn after the answer, and the "do not touch" prompt in the chat format too, which EasyEdit leaves out of it. In the chat format the end of turn and the prompt alone, at the last layer, were not enough.
- MEMIT solves a 9216 by 9216 system, which was moved to main memory. Its second moments came from RELIC's training sentences; the real run needs the Wikipedia sample its authors use, which is a large download.
- `word_hit` counts "Russian Russian Russian" as right. An answer that repeats itself has to be counted apart, for every system.

## Tuning GRACE and WISE (written before the run, 2026-12-26)

`rivals/tune.py`, with EasyEdit changed by `rivals/easyedit.patch`. The facts are the last 100 of `data/dev_facts.json`; no comparison reads them. Facts are written one after the other into the same model and asked at the end, in the served format.

Every setting is read on 20 facts. The best 3 of GRACE and the best 2 of WISE go on to all 100. WISE's two are also read there with its memory split every 50 facts and merged every 100, where its default is 500 and 1000: that is 14 settings for WISE and 12 for GRACE. The score is the mean of three numbers: edit, paraphrase, and the mean of same subject, same relation and unrelated answers that stay the same. An answer that says one word three times counts as wrong. The best score on 100 facts is the setting used against RELIC.

The settings tried are the layer, and what decides when a method acts. For GRACE that is the radius, set around distances measured on these 100 facts: at layer 22 a paraphrase is 4.8 from its own key at the median, a question about the same subject 4.2, another fact's sentence 4.6. So the key cannot tell a paraphrase from other questions there, and GRACE is expected to say few paraphrases at any radius. For WISE it is its margins and the threshold of its gate.

### Result (read 2026-12-27)

All 31 runs finished. On 100 facts the rule picks:

| | own sentence | paraphrase | same subject kept | same relation kept | unrelated kept | score |
|---|---|---|---|---|---|---|
| GRACE, layer 22, radius 3.5 | 1.00 | .08 | .99 | 1.00 | 1.00 | .692 |
| WISE, layer 21, first margins, gate at 0.7 | .04 | .04 | .74 | .77 | .93 | .298 |

GRACE does what was expected: it keeps every edit and says few paraphrases at any radius. Its setting can be used.

WISE's cannot yet. It loses the edits themselves, at 20 facts already (.05 to .20 at every setting), while one or two facts alone were written. With its memory split and merged more often it says .20 to .27 of the own sentences and changes most near answers. No WISE number goes into a comparison before the points below are settled.

### Why WISE loses its edits (checked 2026-12-27, on the processor)

Its gate stays shut. In the chosen run on 100 facts, 14 of the first 20 own sentences get the plain model's answer back; 4 are right and 2 get another answer. The other runs without a split memory look the same (10 to 16 of 20).

The likely reason is our served format. The gate averages a distance over every token of the prompt and compares it with the smallest value seen while editing. The chat markers and the system line are the same in every prompt, the unrelated one of each edit included, so they add little distance and pull the average of a short question down. With six facts in one model, a fact's own sentence stands at .68 to .87 of that smallest value, and the gate's official threshold is .88. The one own sentence that was missed (.68, under our .7) is right when the gate is forced open.

With the memory split every 50 facts at layer 21 none of the 20 is the plain answer, and 13 are another wrong answer: an open gate shows edits written over each other. So a lower threshold should help, and by how much is not known.

Not the cause, on six facts: the weight kept in 32 bits as the authors do, or rounded to bfloat16 after every step, gives the same right and wrong answers. Nor does generating without the cache change one, but the authors' generation test runs without it, so ours will too.

### WISE, second and last round (written before the run, 2026-12-29)

`rivals/tune.py`. After this round no setting of WISE is tried again, whatever it gives. The paper says that WISE had two rounds.

What changes from the first round:

- Written and served in the same chat format. A check in the script compares the tokens before every run. In entry 54 the two differed.
- The side memory is split by the number of edits. "merge" is the authors' proportion, which is 500 and 1000 for 1000 edits: a copy after half of the edits, the two merged after the last. "copies" keeps a copy after every 20 edits and merges none. In entries 54 and 63 the default never merged within 200 edits.
- The gate's threshold is read at .88 (official), .8, .7, .6, .5, .4 and .3. It plays no part in writing, so one written model is asked at all seven.
- The memory is kept in 32 bits and answers are generated without the cache, as the authors do.

Written settings, 12: layers 19, 21 and 23; the two splits; EasyEdit's margins for most models (rate 1.0, 70 steps, beta 20) and for Llama 3.1 (0.9, 30, 10).

Facts, by their place in `data/dev_facts.json`: 1880 to 1899 to pick (20), 1780 to 1879 to compare (100). The two share no subject, and neither shares one with the 192 facts of entries 204 to 206 or with the 100 of the first round. No later comparison may read facts 1780 to 1999.

Choice. The score is that of the first round: the mean of the own sentence, the paraphrase, and the mean share of the three kinds of answers that stay the same; an answer that says one word three times is wrong. On the 20 facts a written setting counts with its best threshold. The best two are written again with all 100 facts in the model and asked at all seven thresholds, because a threshold that is right after 20 edits can be wrong after 100. WISE's setting is the pair with the best score there, the higher threshold on a tie. So WISE is shown at the best of 14 readings on those 100 facts, which favours it.

RELIC is read once on the same 100 facts, with the same questions, scoring and format, one question at a time, with nothing tuned on them. They are development facts with mostly familiar answers and RELIC was developed on this file, which favours RELIC. This is not the comparison of the paper.

A setting that does nothing at all scores .333. That is the floor to read every score against.

Expected. A lower threshold raises the own sentence far above the first round's .04, to between .3 and .7 on 100 facts, and costs answers that should stay. The best score is between .40 and .60.

### Result of the second round (read 2026-12-29)

All 14 runs finished and every edit fitted in memory. Source `rivals/wise-second-round.json`, with the answers of the runs on 100 facts.

On 20 facts layer 23 is best (.494 to .556); layers 19 and 21 stay between .278 and .372. The two that went on keep copies and do not merge. On the other 100 facts, all in the model at once:

| | threshold | own sentence | paraphrase | same subject kept | same relation kept | unrelated kept | score |
|---|---|---|---|---|---|---|---|
| **WISE, chosen**: layer 23, copies, rate 1.0, 70 steps, beta 20 | .88 | .07 | .04 | .87 | .95 | 1.00 | **.350** |
| the same, at the threshold best for its own sentence | .4 | .41 | .12 | .01 | .01 | .38 | .221 |
| the other one: rate 0.9, 30 steps, beta 10 | .88 | .08 | .09 | .67 | .87 | 1.00 | .339 |
| nothing written | | 0 | 0 | 1 | 1 | 1 | .333 |
| RELIC | | 1.00 | .99 | .97 | 1.00 | 1.00 | .993 |

**The expectation failed.** The best score is .350 and not between .40 and .60, and the own sentence reaches .3 to .7 only where nearly every near answer changes. The thresholds best on 20 facts (.5 and .6) give .267 and .226 on 100.

What is wrong with it: the gate alone is not. Fully open, WISE says .41 of its own sentences, and most of the wrong answers (41 of 59, and 52 of 71 in the other setting) are the answer of another stored fact. It is not that later edits erase earlier ones: within a copy the first four facts are said at least as often as the last four. Whether the wrong copy is chosen or the facts mix inside one copy was not separated.

By the rule WISE's setting is the first row, and there is no third round. That row is close to a WISE that does nothing, because the score rewards leaving answers alone. So the paper shows WISE at both thresholds, the chosen one and the one best for its own sentence, and says that it was tuned here on Gemma, with our chat format and one-sentence facts; its authors report other models and formats.

RELIC's row is not a result for the paper: development facts, mostly familiar answers, and a network trained beforehand. Questions about a neighbouring relation, its weak side (entry 207), are not in these measures.

## What is read

| Set | Facts | Why |
|---|---|---|
| Familiar answers | 500 development facts | RELIC's best case: 0.953 of the development answers were seen in training |
| New answers of the relation | 192 (entry 204) | fairer to systems that never saw our answers |
| New names | 192 (entry 204) | the hardest set |

The two kinds stand side by side in the paper's main table, never the first alone. On familiar answers every system is also read at 1, 10, 100 and 500 facts, because the rivals differ most in how they fall.

Per fact: edit, paraphrase, same subject, same relation, unrelated. "Unchanged" is read twice: the same string as before, and whether the new answer leaks into a question it does not belong to. Doc-to-LoRA answers in a shorter style, so the first alone would be unfair to it.

Per system: removal of 50 facts out of 500, whether they are gone, and whether the other 450 still stand; seconds a fact; stored bytes a fact; peak memory. Where a method has no removal of its own (WISE, and MEMIT unless its update is stored), the table says so and gives no number.

Statistics: 95% Wilson intervals, and McNemar's test on the same facts, RELIC against each rival, Holm-corrected.

## Where and how long

At the speeds above, 884 facts take about one hour for GRACE and four for WISE, on the 8 GB card. WISE peaks at 7.2 to 7.4 GB, so a long fact may not fit. MEMIT writes all facts at once and its time for many is not known yet; the solving is done once, the 16 seconds are not to be multiplied. Tuning, 12 settings on 100 facts, would take WISE about five hours, so it starts with 20 facts and only the best settings see all 100.

## Order

1. Environment and ports, one fact each. Done on 2026-12-26.
2. Tuning on the 100 facts.
3. The entry is pinned with the chosen settings, then the development reading.
4. The exam, once, with every system and its settings fixed. RELIC was chosen on these development facts and its rivals were not, so only the exam can carry the paper's claim.

## Open points

- `exam_facts.json` has only 45 answers that were not training answers, so the exam needs new answers from a pool nobody has used. This has to be settled in the exam's rule.
- Gemma 2 may be a bad host for MEMIT with many facts. A second base model where it is known to work would answer that, but RELIC would have to be trained on it too.
- Whether the fact written into the prompt is shown as a reference line. It would not be a part of RELIC.
