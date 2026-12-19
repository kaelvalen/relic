# Closest prior work to routed, per-edit adapter and side-memory knowledge editing (through November 2026)

Search date 2026-11-03. "Already cited" means the key is in `paper/refs.bib`. "New" means it is not; `grep` for SoLA, RRDA, MEMOIR, LadderEdit, Mixture-of-Memories, LightEdit, SCR and EREN in `paper/main.tex` and `paper/refs.bib` returned nothing. Unless a line says "search snippet", I read the claim in the paper's arXiv HTML. Most of that reading was targeted keyword search plus the matching passages, so "not found" means not found in the text I searched, not proof of absence.

RELIC numbers used for comparison, from the paper's macros: wrong route keeps 39.6% of the base model's correct factual answers with note and adapter (`wrBothPct`), 70.5% for the macro `wrAdapterPct`; forcing a random entry on MMLU and ARC costs -0.8 points with adapter (95% CI -2.0 to 0.4) and -2.2 with both; 3.4% to 21.8% of facts need an adapter, 8.8% at 7B (95% CI 7.6 to 10.1), 5.0% for SmolLM3-3B.

## What did MELO, LEMoE, ELDER, GRACE, WISE, WilKE, O-Edit, RECIPE, LTE and their 2025 to 2026 successors actually do?

### Takeaway
Only SoLA (2603.11239, new) matches RELIC's granularity and removal: one LoRA per edit, one key per edit, a threshold, and revocation by deleting the key. MELO, LEMoE and ELDER are per-batch or shared-pool designs, so the paper's line "RELIC's adapters behind an index follow the MELO design" (main.tex line 170) is no longer the nearest comparison. RRDA (2606.14668, new) is nearest on the note-plus-adapter combination, but its adapters appear shared.

### Cited Findings

Comparison table. "Not found" means not found in the text searched.

| Work (status) | Adapter or memory granularity | Selection | Individual removal | Storage per edit | Largest edit count |
|---|---|---|---|---|---|
| [SoLA, 2603.11239](https://arxiv.org/html/2603.11239) (new) | One independent LoRA per edit, rank 4, frozen after training | Last-token hidden state against stored keys; nearest key activates if distance is below α=0.01 | Yes, delete the key. Evidence is an "illustrative experiment": a table of zsRE examples returning to the base prediction | Reports "0.08M additional parameters" on SCOTUS with BERT; whether this is per edit is not stated in the text read | Not confirmed; follows GRACE benchmarks, also UniEdit and WikiBigEdit |
| [RRDA, 2606.14668](https://arxiv.org/html/2606.14668) (new) | One text memory record per edit, plus two rank-8 LoRAs (edit, locality) per run | Validation-selected router (subject, subject+relation, NN, BGE) | Not claimed; bank is "explicit and inspectable" | Not reported | 1,000 per benchmark |
| [LadderEdit, 2610.11160](https://arxiv.org/html/2610.11160) (new) | One LoRA per edit, compressed to the lowest rank passing a probe audit | None of its own: "evaluates storage for edit-local memories, not edit selection" | Not reported | Totals at T=10,000 on Llama-3-8B: exact LoRA 100.93 GB, LadderEdit 19.44 GB (about 10 MB and 2 MB per edit, my division) | 50,000 |
| [Mixture-of-Memories, 2610.25425](https://arxiv.org/html/2610.25425) (new) | Frozen base + two shared neural memories + writable key-value fact store, no per-fact adapter | Dense + TF-IDF score, top-1, logistic gate; the injected answer is copied | Not found; entries are appended | Store "about 15 MB"; neural memories add 3.6 GB on a 7B model | 200 written facts in the write test |
| [MEMOIR, 2506.07899](https://arxiv.org/html/2506.07899v4) (new) | One shared residual memory layer; each edit gets a sparse top-k column subset | Activation-pattern match against threshold τ | Not found | 0.14 GB total at T=10,000, per [LadderEdit Table 6](https://arxiv.org/html/2610.11160) | 15,000 |
| [REPAIR, 2510.01879](https://arxiv.org/html/2510.01879) (new) | Shards of side memory, pruned and reassembled from an error pool | Threshold τ on selective activation | Pruning of pools, not of a named single edit | Not found | N=1,000 in the QA table; dataset table lists WikiBigEdit at 500K |
| [LightEdit, 2604.19089](https://arxiv.org/html/2604.19089), [ACL 2026](https://aclanthology.org/2026.acl-long.145/) (new) | Natural-language memory only, no adapter | NLI selector plus suppression of original knowledge at decoding | Not found | Text entries | 1,000 |
| [MELO, 2312.11795](https://arxiv.org/html/2312.11795) (cited) | Non-overlapping LoRA blocks per batch of edits | Vector-database clusters with radii | Not offered; on a conflict "previous edits falling outside" a cluster are dropped | Not found | 1,392 sequential edits (Hallucination) |
| [LEMoE, 2406.20030](https://arxiv.org/html/2406.20030) (cited) | One frozen expert per data batch | Key-value anchor routing by cosine | Not found | Not found | T=1,000 (ZsRE), T=600 (SelfCheckGPT) |
| [ELDER, 2408.11869](https://arxiv.org/html/2408.11869v3) (cited) | Shared pool: 4 LoRAs per layer, top-2 by a router, fixed parameter count | Router plus deferral to the base | No; edits share LoRAs | 0.08 GB total at T=10,000, per [LadderEdit Table 6](https://arxiv.org/html/2610.11160) | 4,000 |
| [GRACE, 2211.11031](https://arxiv.org/html/2211.11031) (cited) | Key-value codebook. 137 keys for 1,000 zsRE edits (7.30 edits/key), 1,341 keys for 1,392 Hallucination edits | Distance within each key's deferral radius | Not found | zsRE codebook 210,569 scalars, 0.35% of T5 | 1,392 |
| [WISE, 2405.14768](https://arxiv.org/html/2405.14768) (cited) | Shards merged into one side memory (or several kept, WISE-Retrieve) | Trained activation router; top-1 retrieval in Retrieve | No, merged | 0.64% extra parameters and 4% extra VRAM (Merge) | 3,000 |
| [WilKE, 2402.10987](https://arxiv.org/html/2402.10987v2) (new) | In-place weight edit at a chosen layer, no adapter | Layer chosen per edit by pattern matching | No | None added | 1,024 (search snippet), GPT2-XL and GPT-J |
| [O-Edit, 2410.11469](https://arxiv.org/html/2410.11469) (new) | In-place weight edit in orthogonal directions | None at inference | No | "Minimal additional parameters" | T=1,500 in tables, Mistral-7B and Llama3-8B |
| [RECIPE, 2405.03279](https://arxiv.org/html/2405.03279) (cited) | One learned continuous prompt (l=3 tokens) per knowledge entry | Shared embedding space plus learned Knowledge Sentinel instead of a fixed threshold | Not claimed | Not found | 1,000 row read; a higher value not confirmed |
| [LTE, 2402.11905](https://arxiv.org/html/2402.11905) (new) | Text descriptors in a vector memory; base model fine-tuned once beforehand | multi-qa-mpnet top-3 | Not claimed | Text entries | Batch numbers up to 1,000 |
| [WikiBigEdit, 2503.05683](https://arxiv.org/html/2503.05683) (new, benchmark) | Compares editors, RAG and fine-tuning | RAG retrieval | n/a | n/a | 500K+ updates with RAG |

Other details:
- SoLA says "To our knowledge, this is the first time that controllable rollback of editing has been achieved" and states that rollback "does not interfere with other edits" — [SoLA](https://arxiv.org/html/2603.11239). A search snippet called it ICLR 2026; the [arXiv page](https://arxiv.org/abs/2603.11239) and PDF metadata I checked show no venue, so treat the venue as unconfirmed.
- SoLA reports that in MELO, more cluster-centre updates cause more LoRA mismatches and lower accuracy (its Figure 2) — [SoLA](https://arxiv.org/html/2603.11239).
- LadderEdit audits each compressed edit on rewrite, generalization and locality probes at write time and promotes it up a rank ladder on failure. It reports about 5.2x less memory than exact LoRA — [LadderEdit abstract](https://arxiv.org/abs/2610.11160), [full text](https://arxiv.org/html/2610.11160). Submitted 8 Oct 2026, one version. Two summaries disagreed on its insertion latency (86 ms at T=100 or at T=10,000), and I did not resolve this, so no latency figure is used here.
- An informal repository trains one rank-8 LoRA per fact on Qwen2.5-7B with cosine gating: 46/50 on paraphrased questions, per-fact tested only at 50 facts, single seed, status dated 2026-10-23 — [cls-dual-memory](https://github.com/hermesopenclaw39-coder/cls-dual-memory). Not peer reviewed, and its author lists these limits.
- [AdapterSwap, 2404.08417](https://arxiv.org/html/2404.08417) (new) removes data by retraining only the adapter that holds it, reported as up to 80x cheaper than fine-tuning over the entire dataset. This is corpus-partition granularity, not per fact.

### Inferences
- SoLA is the closest to RELIC's adapter store. The differences that remain: SoLA's key is an internal hidden state rather than an external subject and relation match, it has no note, and its removal evidence is an example table rather than an aggregate or bitwise test.
- RRDA's adapters are probably shared across edits. The paper does not say so outright, but it trains two adapters per run and says "our adapter is not expected to store all edited facts by itself". Adapter-only accuracy barely beats base on CounterFact (0.4280 against 0.4138).
- If SoLA's 0.08M is per edit, that is about 320 KB at 32-bit, the same order as RELIC's 373 KB, though on BERT rather than Qwen2.5. The per-edit reading is my assumption: rank 4 on one 768x768 BERT layer is 6,144 parameters, so 0.08M cannot hold hundreds of per-edit modules across several layers.
- The LadderEdit per-edit audit resembles RELIC's write-time check in form, but it decides rank for storage. It does not decide whether an adapter is needed at all.

### Gaps
- SoLA's edit counts were not confirmed from the text.
- I did not find per-edit storage in MELO, LEMoE or RECIPE. These would need the full tables or code.
- Forward citations were not walked systematically in Semantic Scholar. I used keyword searches, Hugging Face paper search and reference lists instead, so a successor could be missing.

## Does any work measure the cost of a wrong route, separately from routing accuracy?

### Takeaway
Not found in this search for fact-level editing: no paper forces a wrong edit or adapter onto unrelated queries and reports the loss. Near measurements exist, but each differs in what it measures. The closest in design is LoGo's cross-domain table, which uses task adapters rather than facts.

### Cited Findings
Actual measurements with a number, nearest first:
- **LoGo (mismatched task adapters).** Accuracy with the GSM8K task: base 3.8, own adapter 14.6, MedQA adapter 2.4, WritingPrompts adapter 1.4. MedQA: base 0.5, own 63.1, others 0.5 and 0.6. WritingPrompts (ROUGE-1): base 20.1, own 22.2, others 20.6 and 20.7. Text says mismatch is "often falling below the base model", yet in this table only the GSM8K row does. Three domain adapters, not facts — [LoGo Table 7, 2511.07129](https://arxiv.org/html/2511.07129), ACL 2026 main per [arXiv comment](https://arxiv.org/abs/2511.07129). I read the table's column order from the stripped HTML, so verify it against the PDF before citing the cells.
- **LoRA as Knowledge Memory, Q9.** Top-1 embedding routing over per-paper LoRAs "can even underperform single LoRA", attributed to "activating an irrelevant module". Reported as a figure; I did not extract numbers. It measures loss on queries that should have reached a module, not unrelated queries — [2603.01097](https://arxiv.org/html/2603.01097v1), ICML 2026 per [arXiv comment](https://arxiv.org/abs/2603.01097).
- **CoRSA.** With 5 CounterFact splits and one LoRA each: "94.61% of the gap" to the upper bound is "caused by routing errors" (generality 61.94 against 66.27). This attributes loss on in-scope queries to routing; it does not measure harm to unrelated ones — [2602.03696](https://arxiv.org/html/2602.03696).
- **WISE, loss ablation.** Without the activation margin loss L_a, locality falls from 1.00 to 0.72 at T=1,000 (T=1: 0.93, T=10: 0.88, T=100: 0.81) — [WISE Table 7](https://arxiv.org/html/2405.14768). This removes a training loss on a merged side memory. It is not forced activation of one wrong edit.
- **RRDA.** "No-route" is a routing metric: BGE on CounterFact 0.4900, subject-only on ZsRE 0.0000. The output-level number is memory-only locality on ZsRE: 0.7600 on Llama against 0.8800 full, and 0.6938 against 0.8712 on Qwen3, because "same-subject relation-specific locality prompts can still be exposed to an irrelevant edit" — [RRDA Tables 3 and 4](https://arxiv.org/html/2606.14668). No test forces an unrelated query through a route.
- **Mixture-of-Memories.** Writing 200 facts changed one of 400 unrelated correct answers (Llama EM 99.00 to 98.50). This is an unforced false-accept count, and the authors expect wrong accepts to grow with the store — [2610.25425](https://arxiv.org/html/2610.25425).
- **Routing-only measures that resemble but do not measure cost.** LEMoE's routing consistency compares expert selection between training and test — [LEMoE](https://arxiv.org/html/2406.20030). SoLA's Figure 2 plots MELO mismatches alongside ERR and TRR on SCOTUS — [SoLA](https://arxiv.org/html/2603.11239).

### Inferences
- RELIC's forced-route measure (39.6% retention on factual questions, and a much smaller loss on MMLU and ARC) has no fact-level counterpart in what I found. "Not found in this search" is the wording the paper can support.
- The contrast between factual questions and multiple-choice benchmarks is also absent from the near measurements above.
- An ordinary locality score mixes the rate of misrouting with the damage per misroute. Only LoGo separates the second factor, and at task level.

### Gaps
- I did not extract numbers from the LoRA-memory Figure 6.
- I could not confirm from any paper whether a forced wrong-edit test exists in a supplement or code repository.

## Does any work combine a retrieved note with an adapter or weight edit, and measure each tier, including how many facts need the parametric tier?

### Takeaway
Yes for the combination and for tier contribution: RRDA reports a memory, adapter and full ablation, and LoRA-as-memory reports LoRA plus in-context hybrids. Not found in this search: a per-fact count of how many facts need the parametric tier. RELIC's combination is therefore not new as a combination, but its per-fact tier share is.

### Cited Findings
- **RRDA ablation, overall probability-preference accuracy** (base / adapter-only / memory-only / full): Llama CounterFact 0.4138 / 0.4280 / 0.7858 / 0.8180; Llama ZsRE 0.4375 / 0.4900 / 0.8413 / 0.8946; Llama MQuAKE-CF 0.2928 / 0.5278 / 0.9234 / 0.9922; Qwen3 CounterFact 0.4290 / 0.4340 / 0.8020 / 0.8133; Qwen3 ZsRE 0.4438 / 0.5142 / 0.8283 / 0.8933; Qwen3 MQuAKE-CF 0.3122 / 0.5112 / 0.9272 / 0.9906. The authors conclude "the main gain comes from explicit memory" — [RRDA Table 3](https://arxiv.org/html/2606.14668). Submitted 12 Jun 2026, v4 28 Jun, no venue on the [arXiv page](https://arxiv.org/abs/2606.14668).
- RRDA limits, stated by its authors: baselines are "resource-matched PEFT-style implementations, not official reproductions", and MQuAKE-CF locality is synthetic — [RRDA](https://arxiv.org/html/2606.14668).
- **LoRA as Knowledge Memory Q13** pairs single and multi-LoRA with ICL or RAG. Implication stated: "outperforming standalone LoRA, RAG, or ICL". Its Table 2 is mixed: Qwen3-8B QuALITY ICL 72.89, Single LoRA + ICL 67.49, Multi-LoRA Top-3 + ICL 76.26; Llama-3.1-8B QuALITY ICL 70.20, Multi-LoRA Top-3 + ICL 69.22. Modules store documents and the tasks are NarrativeQA and QuALITY, not single facts — [2603.01097](https://arxiv.org/html/2603.01097v1).
- **MemEIC** is a hybrid external and internal editor with dual external memory and dual LoRAs, in a multimodal setting; cited through a search snippet and through RRDA's related work. I did not read its tier breakdown — [DailyArXiv listing](https://github.com/asdfo123/DailyArXiv/issues/381).
- **Mixture-of-Memories** attributes gains to memory channels, but its explicit tier is answer copying with no parametric per-fact tier — [2610.25425](https://arxiv.org/html/2610.25425).
- **Notes alone.** SCR recommends "against altering model parameters for minor knowledge updates"; on Llama-2 ZsRE it reports reliability 79.78, generalization 65.18, locality 99.52, average 71.40 — [SCR, 2503.05212](https://arxiv.org/html/2503.05212). EREN edits by prompting FLAN-T5 and scales to "thousands of edits" — [EREN, 2403.17431](https://arxiv.org/html/2403.17431). LightEdit is retrieval and decoding only — [LightEdit](https://arxiv.org/html/2604.19089). WikiBigEdit finds retrieval augmentation "outperforms any editing method" on realistic edits at scale — [WikiBigEdit](https://arxiv.org/html/2503.05683). The informal repo reports ICL at least as accurate at every scale it tried — [cls-dual-memory](https://github.com/hermesopenclaw39-coder/cls-dual-memory).

### Inferences
- Nearness of RRDA to RELIC: same router plus memory plus LoRA on routed queries, frozen base, and a memory-contribution ablation. Differences: shared adapters (inferred), a locality adapter active on unrouted queries where RELIC leaves the base untouched, probability preference rather than free generation, 7B to 8B in 4-bit only, no removal, and no forced route. Its question is which tier adds more on average. RELIC asks for which facts the adapter is needed.
- RRDA's Table 3 and RELIC's 3.4% to 21.8% point the same way: memory does most of the work. This supports RELIC's "optional tier" finding but also means that finding is not a surprise against 2026 literature.

### Gaps
- MemEIC was not read in full, and I did not check it for a share-of-facts figure.

## Does any work measure how the need for parametric editing changes with base model size?

### Takeaway
Not found in this search. Work exists on how size affects adapter quality or editability, including Qwen3 from 0.6B to 14B, but none asks what share of facts still needs a parametric tier when a note is present.

### Cited Findings
- **LoRA as Knowledge Memory Q6.** Qwen3 at 0.6B, 1.7B, 4B, 8B and 14B with identical data: LoRA performance grows with size non-linearly, with "significant gains from 0.6B-1.7B and 8B-14B, minimal improvement from 1.7B-8B". This measures closed-book internalization, not need given a note. It is the nearest same-family sweep — [2603.01097](https://arxiv.org/html/2603.01097v1).
- **KnowFM 2026 workshop.** ROME on small models (about 2B to 3B) with an 8B baseline: edit success "tracks architectural concentration more than model size", Llama-3B 85.7% and Gemma-2B 33%. No in-context comparison in the abstract — [ACL Anthology](https://aclanthology.org/2026.knowfm-1.13/).
- **REPAIR.** On DeepSeek-R1-1.5B, Qwen2.5-7B and LLaMA-3-8B: the 1.5B model has higher correction at small N but degrades quickly as N grows. The paper offers parameter redundancy as the explanation, which is the authors' interpretation — [REPAIR](https://arxiv.org/html/2510.01879).
- **Pythia and OLMo study.** Larger models show stronger parametric preference at the end of training. Search snippet only, not read — [2510.02370](https://arxiv.org/html/2510.02370v2).
- **SoLA, LadderEdit, RRDA and Mixture-of-Memories** run on several models but do not report a size effect on tier need. SoLA's stated reason for its model comparison is robustness — [SoLA](https://arxiv.org/html/2603.11239); RRDA uses only 8B-class models — [RRDA](https://arxiv.org/html/2606.14668).

### Inferences
- RELIC's sweep (Qwen2.5 at 0.5B to 7B plus SmolLM3-3B, smallest model needing the fewest adapters) has no direct counterpart found. Its "size does not explain the rest" result sits well with the KnowFM finding that concentration beats size, but the two measure different things, so this is a resemblance and not a confirmation.

### Gaps
- No search covered every size-sweep paper. Same-family sweeps with a note present could exist in applied or non-English venues.

## Is there 2025 to 2026 work that makes RELIC's approach obsolete, or that has already published its main combination?

### Takeaway
Not found in this search: no paper publishes the full combination (per-fact LoRA, system-prompt note, external subject and relation router with threshold, at most one entry, individual removal, tier share and forced wrong-route cost). Each part except the last two has been published since March 2026, however, so "the combination with notes" and "removal of individual facts" no longer differentiate RELIC by themselves and the related work section should change.

### Cited Findings
- **Per-edit LoRA, key, threshold and removal:** [SoLA](https://arxiv.org/html/2603.11239), submitted [11 Mar 2026](https://arxiv.org/abs/2603.11239).
- **Router, memory and LoRA with ablation:** [RRDA](https://arxiv.org/html/2606.14668), submitted [12 Jun 2026](https://arxiv.org/abs/2606.14668).
- **Per-edit LoRA storage and write-time probe audit:** [LadderEdit](https://arxiv.org/abs/2610.11160), 8 Oct 2026. Effective through 50,000 edits; average 0.86 on WikiBigEdit against MEMOIR 0.69 — [full text](https://arxiv.org/html/2610.11160).
- **Frozen model plus writable top-1 gated store:** [Mixture-of-Memories](https://arxiv.org/abs/2610.25425), 18 Oct 2026. MoM warns that a growing store "raises the chance that a wrong fact is retrieved and accepted" — [full text](https://arxiv.org/html/2610.25425).
- **Scale pressure on adapters.** Exact per-edit LoRA is about 100 GB at 10,000 edits on Llama-3-8B against 0.08 to 0.14 GB for ELDER and MEMOIR — [LadderEdit Table 6](https://arxiv.org/html/2610.11160). MEMOIR is at NeurIPS 2025 — [proceedings](https://papers.neurips.cc/paper_files/paper/2025/hash/809a560bf60984be05180c071c352eaa-Abstract-Conference.html).
- **Editing versus retrieval pressure on the whole idea.** LoRA memory "is rarely a standalone solution" — [2603.01097](https://arxiv.org/html/2603.01097v1). See also [SCR](https://arxiv.org/html/2503.05212) and [WikiBigEdit](https://arxiv.org/html/2503.05683).

### Inferences
- None of these makes RELIC obsolete. Each lacks the note-gated adapter share, the forced wrong-route cost, or per-fact removal paired with notes. The residual distinct claims are those two measurements, plus operations reported together in one system.
- RELIC's measured wrong-route cost and the near-universal lack of such a measure are the strongest remaining distinct contribution. Tier share across sizes is the second.
- Suggested paper changes for the author to decide:
  1. Add SoLA and RRDA to `refs.bib`, and probably LadderEdit, Mixture-of-Memories, MEMOIR and LoRA as Knowledge Memory.
  2. Rework main.tex line 170 to 172, since MELO is no longer the nearest design.
  3. Add rows for SoLA and RRDA to `tables/positioning.tex`.
  4. Do not claim first removal or first note-plus-adapter combination. SoLA already claims first rollback, and its evidence is lighter than RELIC's could be.
- A reviewer who knows these preprints could call RELIC's architecture concurrent or derivative. SoLA (March 2026) and RRDA (June 2026) predate this repository's first commit (2026-09-13), while LadderEdit and Mixture-of-Memories (October 2026) follow it, so priority should be argued only on the measurements.

### Gaps
- LightEdit, SCR and LTE were included as note-side comparisons only. The 500K+ WikiBigEdit RAG figures and "DOW-KE" and "Hybrid-Policy Self-Editing" (titles only in the [DailyArXiv listing](https://github.com/asdfo123/DailyArXiv/issues/381)) were not read, so the last two remain unchecked candidates.
- I searched in English only, with no systematic forward-citation crawl and no OpenReview sweep. Preprints from the last few weeks may be under-indexed.
