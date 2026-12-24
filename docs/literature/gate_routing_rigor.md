# Write-time gates, open-set routing calibration, and evaluation rigor in knowledge editing (through November 2026)

Conventions used in these notes.
- `[bib: key]` means the work is already in `paper/refs.bib`. `[not cited]` means it is not. Everything without a `bib` tag is not cited.
- Search date is 2026-11-03. Tools were web search, arXiv API (title and abstract search, sorted by date), and page fetches. Absence claims are limited to "not found in this search".
- Most 2026 items are unreviewed arXiv preprints unless a venue is stated. Numbers were extracted from fetched HTML by a summarizing model and were not checked line by line against the PDFs. Check any number against the paper before citing it.
- `refs.bib` currently has no conformal, preregistration or canary entries (grep returned nothing).

## Q1. Does any knowledge editing or adapter work gate an edit at write time with a held-out divergence or side-effect test?

### Takeaway
Not found in this search for fact edits: no knowledge-editing or adapter paper was found that measures a divergence on held-out prompts and rejects the edit on failure. The gating pattern itself is not new, though. FORGE (October 2026) rolls back candidate edits on a toxicity check, and hosted fine-tuning services block jobs after a post-training evaluation. So the defensible claim is the specific combination, not "first write gate".

### Cited Findings

**Closest gate precedents**
- FORGE (Hsu et al., 4 Oct 2026, preprint) proposes a weight edit, re-decodes the same repair prompt, and accepts only if sentence-level toxicity does not rise by more than epsilon = 0.02. Otherwise it rolls back and retries. This is a true write-time decision. It has no held-out set, no divergence measure and no general regression set, and it targets toxicity and bias repair, not facts. The run was on GPT-2: 16 commits and 1 rollback across 17 trials. The authors say guarantees cover only samples in the repair, list held-out extension as future work, and do not bound cumulative drift. No calibration of epsilon is described. — [arXiv:2610.05190](https://arxiv.org/html/2610.05190) [not cited]
- GPT-4o fine-tuning reportedly adds an output evaluation after training that blocks the job if harmful outputs are detected, on top of input dataset moderation. The authors found the screening inconsistent. This is third-party description, and official thresholds were not found in this search. — [Scaling Trends for Data Poisoning, arXiv:2408.02946](https://arxiv.org/pdf/2408.02946)
- Azure OpenAI documents a similar post-training, pre-deployment evaluation that fails deployment when harmful content is detected in outputs. — [Microsoft Learn](https://learn.microsoft.com/ka-ge/azure/ai-services/openai/how-to/fine-tuning-safety-evaluation)
- ease.ml/ci is a continuous-integration system for ML models with statistical guarantees on integration conditions, for example one accuracy point of error tolerance at 0.999 reliability with about 2K labels per test. It is the closest statistical precedent found for "how many test prompts does a gate need". — [arXiv:1903.00278](https://arxiv.org/abs/1903.00278)
- CheckList formalizes behavioral and regression testing of NLP models, but as a testing methodology, not an automatic commit decision (scope judged from title and prior knowledge; not re-read). — [arXiv:2005.04118](https://arxiv.org/abs/2005.04118)
- Practitioner evaluation gates that block checkpoints on metric thresholds are common in vendor and blog material. This is low-quality evidence, but it shows the pattern is ordinary engineering practice. — [The Neural Base](https://theneuralbase.com/unsloth/learn/advanced/evaluation-gate-before-deployment/); [FutureAGI](https://futureagi.com/blog/evaluating-fine-tuned-llms-2026/)

**Monitors and metrics that do not reject**
- The Butterfly Effect paper says benchmarking after each edit is necessary to prevent collapse but too expensive, and proposes perplexity as a surrogate correlated with downstream performance. This is the nearest knowledge-editing motivation for a cheap per-edit check. The abstract describes a metric, not an automatic rejection rule. — [arXiv:2402.09656](https://arxiv.org/abs/2402.09656) [not cited]
- CounterFact+ adds a KL-divergence-based specificity metric and finds low specificity in editing methods. It is the direct precedent for KL as a side-effect measure, used for evaluation only as far as the abstract shows. — [arXiv:2305.17553](https://arxiv.org/abs/2305.17553) [not cited; strong candidate]
- KnowledgeSmith tracks KL and Fisher scores as editing proceeds, reporting that they grow with training size (per search excerpt; full text not read). — [arXiv:2510.02392](https://arxiv.org/html/2510.02392) [not cited]

**Divergence or Fisher used to shape the edit, not to judge it**
- KLOD (Aug 2026, EMNLP 2026 Findings) preserves the non-target distribution inside the training objective. No write-time rejection appears in the abstract. — [arXiv:2608.27839](https://arxiv.org/abs/2608.27839) [not cited]
- FisherEdit (19 Oct 2026) penalizes changes to high-Fisher parameters using a diagonal estimated once on 1,000 MMLU examples, and 50 examples retain most of the benefit. KL pre-versus-post on a reference set appears in its theory as the locality cost, not as a reported metric. Every edit is applied and none is rejected. — [arXiv:2610.25914](https://arxiv.org/html/2610.25914) [not cited]
- EWC is the classical Fisher penalty [bib: kirkpatrick2017ewc]. Influence functions are cited in the paper [bib: koh2017influence, grosse2023influence]. A search for influence functions used as a knowledge-editing side-effect measure returned no such work (not found in this search).

**After-the-fact and adjacent work**
- Selective reversal of already-committed edits exists (EMNLP 2026 Findings). The abstract does not describe a commit decision. — [arXiv:2609.02091](https://arxiv.org/abs/2609.02091)
- ALOE calibrates per-edit gate thresholds at construction so the worst negative falls below a dead zone. That threshold is query-time activation calibrated per edit, and no rejection of the edit itself is described. — [arXiv:2609.29269](https://arxiv.org/html/2609.29269) [not cited; closest competitor, see Q3]

**Why a per-edit check matters**
- Single-edit locality stays high under both synthetic and wild evaluation, while sequential locality averages 21.3% after 1,000 edits. — [Mirage, arXiv:2502.11177](https://arxiv.org/html/2502.11177) [bib: yang2025mirage]
- A conservatively tuned LoRA left MMLU unchanged to four decimals after 1,000 sequential edits, yet the spread of evidence arbitration across untouched facts fell by 36%. Aggregate canaries can miss this kind of damage. — [arXiv:2609.29587](https://arxiv.org/abs/2609.29587) [not cited]

### Inferences
- Comparison along three axes. Regularizers (KLOD, FisherEdit, EWC) act before the outcome and cannot refuse. Evaluation metrics (CounterFact+, KnowledgeSmith) observe the outcome and do not act. FORGE and RELIC observe and act. RELIC differs from FORGE by using held-out prompts and a distribution-level measure, and by targeting fact adapters.
- Suggested paper wording: "we did not find a knowledge-editing system that rejects an edit based on a held-out divergence test; the nearest gate is FORGE, which checks toxicity on the repaired sample". Avoid "first" and avoid implying gates are new, since fine-tuning APIs and ease.ml/ci precede this.
- Weakest point of the gate relative to the literature: kappa = 0.968 comes from one model and has no finite-sample statement. Conformal p-values ([arXiv:2104.08279](https://arxiv.org/abs/2104.08279)) would replace a fixed constant by a rank against divergences of known-clean adapters on the same model, and offer false discovery control over a batch of writes. Exchangeability is doubtful once adapters accumulate (see Q2), so this needs a test before any claim. This application is my proposal and was not found in the literature.
- Forty canaries give a coarse estimate of a mean divergence. An ease.ml/ci style sample-size calculation would turn "40" from a choice into a stated tolerance and reliability.
- Fisher and influence measures are parameter-side or attribution-side predictions. A held-out divergence is a direct behavioural measurement on the actual outputs, so it does not need a curvature approximation, but it sees only what the canaries cover. FisherEdit's stable Fisher diagonal after 1,000 edits suggests a Fisher check could be cheap, but that is an extrapolation from a regularizer result.

### Gaps
- OpenAI's own documentation of the fine-tuning evaluation and its thresholds was not found in this search.
- Patents and industrial systems were not searched.
- Full KLOD text was not read, so the exact divergence in its objective is unconfirmed. KnowledgeSmith's numbers come from a search excerpt only.
- "Canary prompts" as a literal term in editing or fine-tuning: not found in this search.

## Q2. What calibration methods apply to rejecting queries outside a store, with what guarantees, and has any been applied to scope classifiers or edit routing?

### Takeaway
Rich tooling exists, but the guarantee that is cheap to get (bounded false rejection of in-store queries) is not the one RELIC needs (bounded near-relation leakage). Controlling leakage needs labelled near-relation calibration negatives that are exchangeable with natural questions. Conformal calibration applied to SERAC-style scope classifiers or edit routing was not found in this search.

### Cited Findings

**Foundations**
- Split conformal outlier testing produces p-values with false discovery control across test points. — [Bates et al., arXiv:2104.08279](https://arxiv.org/abs/2104.08279)
- Conformal risk control bounds the expected value of any monotone loss, tight up to O(1/n), with extensions to distribution shift. — [arXiv:2208.02814](https://arxiv.org/abs/2208.02814)
- Learn then Test recasts risk control as multiple testing, and covers simultaneous control of outlier type-1 error and coverage. — [arXiv:2110.01052](https://arxiv.org/abs/2110.01052)
- Selective classification sets a desired risk level and rejects as needed, with a high-probability guarantee. — [Geifman and El-Yaniv, arXiv:1705.08500](https://arxiv.org/abs/1705.08500)
- Selective Conformal Risk Control combines a selection stage with risk control on the selected subset. — [arXiv:2512.12844](https://arxiv.org/abs/2512.12844)
- Clustered conformal prediction pools classes with similar score distributions, targeting class-conditional coverage when each class has few labels. — [Ding et al., arXiv:2306.09335](https://arxiv.org/abs/2306.09335)
- Conditional guarantees interpolate between marginal and conditional validity via covariate-shift classes. — [Gibbs et al., arXiv:2305.12616](https://arxiv.org/abs/2305.12616)
- Weighted conformal prediction handles violated exchangeability and drift. — [Barber et al., arXiv:2202.13415](https://arxiv.org/abs/2202.13415)

**Applied to retrieval and OOD rejection**
- SCOPE (2026) is a pre-generation rejection gate with an in-distribution-only conformal threshold, bounding false rejection by epsilon + 1/(M+1). It explicitly does not guarantee OOD rejection, and power is only empirical. Reported conformal false rejection on one near-domain setting (Clinc-Banking) was 0.0857 against a 0.05 target. Certification is relative to the frozen representation. — [arXiv:2606.21255](https://arxiv.org/html/2606.21255)
- C3R (July 2026) certifies per-domain contamination budgets at top-K and abstains when a budget is infeasible, with calibration per domain on labelled held-out queries. The bound includes a router-error floor, so the tightest certifiable budget depends on router quality. Over 1,000 resampled calibrations it had zero per-domain violations, while marginal conformal risk control violated one domain's budget in 100% of draws. — [arXiv:2607.14157](https://arxiv.org/html/2607.14157)
- TRAQ gives end-to-end conformal sets for RAG. — [arXiv:2307.04642](https://arxiv.org/abs/2307.04642)
- Conformal filtering immediately after retrieval controls context composition. It targets evidence coverage, not abstention. — [arXiv:2511.17908](https://arxiv.org/html/2511.17908)
- A 2026 scoping review has an abstention-aware RAG category. — [doi:10.1098/rsta.2026.0061](https://doi.org/10.1098/rsta.2026.0061)
- A reported limit: exchangeability does not hold a priori for retrieval scores at finite depth. — [arXiv:2605.05244](https://arxiv.org/html/2605.05244v1) (search excerpt only)

**Open-set intent, the closest task analog**
- Sali and Toraman study near-OOD (same domain, different intent) with LLMs without fine-tuning, and propose a hybrid: small classifiers for in-scope intents plus LLM generalization for OOD. The abstract gives no numbers. — [Findings of EMNLP 2025](https://aclanthology.org/2025.findings-emnlp.791/)

**Edit-routing specifics**
- INLAY: raising a confidence threshold from 0.85 to 0.97 changed no decisions because wrong retrievals already scored above 0.97, and tuning the verifier threshold barely moved false fires (18.33% to 18.22%). A learned head reached 0.956 AUROC on MQuAKE-CF, but the author concludes it mainly suppresses misfiring gates. — [arXiv:2608.26292](https://arxiv.org/html/2608.26292) [not cited; must-read]
- RECIPE uses a learned "knowledge sentinel" threshold for retrieval (from prior knowledge of the paper; not re-read in this search). — [arXiv:2405.03279](https://arxiv.org/abs/2405.03279) [bib: chen2024recipe]
- ALOE's calibration sets thresholds from worst negative and worst positive per edit, with a transferred-threshold negative FPR of 0.0418. This is deterministic per-edit calibration without a statistical guarantee. — [arXiv:2609.29269](https://arxiv.org/html/2609.29269)
- A title and abstract search for "knowledge editing" with conformal, scope classifier, open-set or calibration returned only ALOE, INLAY and one multimodal paper. No conformal scope classifier was found in this search.

### Inferences
- RELIC's 5% dev false-positive threshold is only as good as the dev negative population. The 30% near-relation rate indicates that population does not represent near-relation questions. Any calibration method inherits this.
- Practical mapping for RELIC:
  - Per-relation thresholds (30% to 17%) are group-conditional calibration in informal form. Clustered conformal is the natural way to formalize them, particularly for relations with few calibration examples.
  - Since a query's relation is itself inferred, C3R's router-error floor is the honest form of the bound. Expect the guarantee to be vacuous where the relation encoder confuses relations.
  - To bound near leakage directly, calibrate with conformal risk control or Learn then Test on natural near-relation negatives, using a split disjoint from anything used for mining. State the exchangeability assumption next to the number.
- SCOPE's 0.0857 against a 0.05 target is a warning that near-domain settings can miss nominal levels empirically.
- INLAY's threshold insensitivity suggests inspecting RELIC's score overlap first. If near-relation scores overlap positives, no threshold or calibration method fixes that, and the fix must improve the score (Q3).

### Gaps
- Conformal or selective methods applied to SERAC, RECIPE or adapter routing: not found in this search.
- Any distribution-free guarantee on out-of-scope rejection power without out-of-scope calibration data: not found in this search, and SCOPE explicitly disclaims one.
- No per-relation sample-size guidance specific to this setting was found.

## Q3. Why might hard-negative mining fail here, and which alternatives work on near-relation confusion?

### Takeaway
Evidence is mixed. Mining is known to fail through false or ambiguous negatives and through training shortcuts, but ALOE reports a large gain with same-subject negatives, at a heavy paraphrase cost that resembles RELIC's "moved the leakage". The strongest direct evidence for an alternative is LLM-as-verifier in EREN: 95.9 same-subject behaviour preservation against 33.1 for SERAC. That evidence comes from an older setting and needs testing on natural questions.

### Cited Findings

**Evidence on why mining fails**
- Mined hard negatives can include false negatives and ambiguous passages that partly answer the query, adding label noise. — [ARHN, SIGIR 2026, arXiv:2604.11092](https://arxiv.org/abs/2604.11092)
- Retrieval proximity does not indicate whether a candidate actually conflicts with the target. — [CA-HNM, arXiv:2610.35045](https://arxiv.org/html/2610.35045)
- Generated negatives often degrade retrieval. Named failure modes are drift from what the query needs, and a shortcut where the model separates negatives by origin rather than relevance. — [When Hard Negatives Hurt, KDD 2026, arXiv:2606.01304](https://arxiv.org/abs/2606.01304)
- Metric learning's claimed gains were found marginal once experimental flaws were corrected, which is a caution about expecting loss or sampling changes to help. — [A Metric Learning Reality Check, arXiv:2003.08505](https://arxiv.org/abs/2003.08505)
- FaceNet mines semi-hard negatives because the hardest ones can cause bad local minima early in training (from prior knowledge of section 3; only the abstract was checked here). — [arXiv:1503.03832](https://arxiv.org/abs/1503.03832)
- Hardness-controlled sampling is designed around the false-negative problem in unsupervised contrastive learning. — [Robinson et al., arXiv:2010.04592](https://arxiv.org/abs/2010.04592)

**Evidence that mining can work (conflicting)**
- ALOE trains asymmetric maps with paraphrases as positives and locality and same-subject different-relation prompts as negatives. It reports 16-way same-subject top-1 of 0.8576 against 0.3117 for raw activations, and scope AUC of 0.9976 against 0.6365. Its costs: generalization 0.217 to 0.472, and rephrase gate activation of 0.057 against 0.860 for original requests. The authors call generalization the main limitation. — [arXiv:2609.29269](https://arxiv.org/html/2609.29269)
- CA-HNM improves on a rank-matched control in 6 of 8 configurations, with Delta = +0.0911 NDCG@10 in one. However, baselines often score higher in absolute terms, and it uses dev partitions with as few as 32 queries. — [arXiv:2610.35045](https://arxiv.org/html/2610.35045)
- Enterprise hard-negative mining for re-rankers reports benefit (abstract level). — [ACL 2025 Industry, arXiv:2505.18366](https://arxiv.org/abs/2505.18366)

**Alternatives**
- LLM as verifier. EREN retrieves top-5 notes, then the LLM reads them and may output "unanswerable", falling back to parametric knowledge. Same-subject behaviour preservation on CounterFact: EREN 95.9, SERAC 33.1, SERAC plus data augmentation 63.4, one-step MRC 25.1. Neighbor-subject: 97.0, 89.3, 89.4, 13.7. The paper notes preservation falls as more notes are retrieved. — [Chen et al., LREC-COLING 2024, arXiv:2403.17431](https://arxiv.org/html/2403.17431) [not cited; high priority]
- Hybrid routing: a small classifier for known classes, the LLM for OOD. — [Findings of EMNLP 2025](https://aclanthology.org/2025.findings-emnlp.791/)
- LLM filtering of mined negatives combined with relabeling beats either step alone on BEIR. — [ARHN](https://arxiv.org/abs/2604.11092)
- Relation-aware stacked gate: absolute threshold, margin over runner-up, and a relation-residual check. INLAY still names same-subject different-relation precision as its main open weakness. — [arXiv:2608.26292](https://arxiv.org/html/2608.26292)
- Full-request keys over relation-only keys: an entity-neutral key collapsed 632 edits onto 179 addresses, while a full-request key kept all 632 distinct. — [ALOE](https://arxiv.org/html/2609.29269)
- Structured negatives: share all query entities with the positive but contain no answer. This is the closest analog to same-subject different-relation, in KB curation. — [arXiv:2504.10613](https://arxiv.org/pdf/2504.10613)
- Rule-based incompatibility from a structured domain model used only offline for mining. — [CA-HNM](https://arxiv.org/html/2610.35045)
- Cross-encoders score query and candidate jointly and are standard for second-stage reranking, but no evaluation on edit routing or same-subject relation confusion was found. — [Bag of Tricks, ECIR 2022](https://cs.uwaterloo.ca/~jimmylin/publications/Pradeep_etal_ECIR2022.pdf); [Pretrained Transformers for Text Ranking, arXiv:2010.06467](https://arxiv.org/abs/2010.06467)

### Inferences
Hypotheses for RELIC, all untested, with the cheapest check for each.
- **Threshold artefact.** Mining reshapes score distributions, and the threshold is then re-tuned at 5% dev FPR on negatives that may not include near relations. That could raise near routing (30% to 52%) without the representation getting worse. Check: compare near-versus-positive AUROC before and after mining. If AUROC holds, the problem is calibration, not representation.
- **Closed-set whack-a-mole.** Confusion-matrix mining only pushes observed pairs apart, which may move mass onto unmined relations. This matches "moved, not removed". Check: per-pair confusion deltas on a split of relations never mined.
- **Provenance shortcut.** If mined negatives differ in style from natural questions, the encoder can learn their origin, as described for generated negatives. Check: score mined and natural near-relation questions for the same relation pairs.
- **Label ambiguity.** The false-negative literature mostly concerns incomplete judgments, which RELIC's relation labels largely avoid, so this explanation fits only partly. It may apply to truly overlapping attributes, where a stored fact could reasonably answer the question.
- **Paraphrase trade-off.** ALOE's gain came with a rephrase collapse. RELIC should report in-scope paraphrase recall next to every near-routing number, which the 5% FPR framing could hide.

Recommended order, by evidence strength and cost:
1. A second-stage LLM check, phrased as "which attribute does this question ask about?" against the stored relation list. EREN's evidence is the strongest found. Asking for the attribute rather than reading a note is my own variant and has no direct evidence. It would avoid keeping fact text, if that matters to RELIC's design (not checked).
2. A cross-encoder on query and relation description, trained on the same split discipline. General evidence only.
3. Margin and relation-residual gating, as in INLAY. Cheap, but INLAY's own weakness remains.
4. Full-request keys. ALOE's collapse result is about activation addresses, and a transfer to RELIC's sentence-level relation encoder is an assumption.

### Gaps
- Direct evidence of hard negatives moving leakage between near relations in editing: not found in this search.
- One search summary said hard negatives "are only effective after being filtered according to an independently trained cross-encoder", but the source paper could not be attributed, so it is not used as a finding.
- EREN's results use FLAN-T5 and CounterFact-derived negatives, not natural attribute questions. No replication on a modern LLM was found in this search.
- Latency and cost of a second LLM pass at query time were not researched.

## Q4. Preregistration, negative-result venues, and critiques of knowledge-editing evaluation

### Takeaway
Preregistration is established and visibly growing in ML preprints, but no preregistered knowledge-editing study was found in this search, and no registered-report track at an ML or NLP venue was found. So RELIC's method is not novel for ML but looks unusual for this subfield, and 124 entries with recorded failures is uncommon among the works seen. Evaluation critiques are extensive and RELIC should answer Mirage's checklist and INLAY's benchmark argument directly. A published critique of substring scoring in knowledge editing was not found, so the word-boundary audit may be a small original contribution.

### Cited Findings

**Preregistration in ML and NLP**
- van Miltenburg et al. argue for preregistration and registered reports in NLP and offer a question set. At the time, they knew of no NLP journal offering registered reports. — [NAACL 2021](https://aclanthology.org/2021.naacl-main.51/); [arXiv:2103.06944](https://arxiv.org/abs/2103.06944)
- Hofman et al. give a lightweight template for predictive modeling and a qualitative study with ML researchers. — [arXiv:2311.18807](https://arxiv.org/abs/2311.18807)
- NeurIPS pre-registration workshops ran in 2020 and 2021, per secondary description in a search summary (primary page not fetched). — [arXiv:2311.18807](https://arxiv.org/pdf/2311.18807)
- Recent examples show active practice, including null results by preregistered rule and external registries. A Zenodo-registered paired comparison found no effect of interest (d = -0.2 points, 95% CI [-2.7, +2.5]). — [arXiv:2611.02334](https://arxiv.org/abs/2611.02334)
- Further recent examples, listed by the arXiv title search: [arXiv:2610.34379](https://arxiv.org/abs/2610.34379), [arXiv:2611.01313](https://arxiv.org/abs/2611.01313), [arXiv:2611.00643](https://arxiv.org/abs/2611.00643), [arXiv:2610.40893](https://arxiv.org/abs/2610.40893), [arXiv:2610.39065](https://arxiv.org/abs/2610.39065). These were seen by title only, except where noted.
- Keita and Homan argue conferences should require tamper-evident attestation of results (K-Veritas). Their abstract does not cover pre-commitment before a run. — [arXiv:2605.08586](https://arxiv.org/abs/2605.08586)
- A title and abstract search combining "knowledge editing" with preregistration terms and reproducibility returned nothing preregistered: [arXiv:2601.16781](https://arxiv.org/abs/2601.16781) and [arXiv:2406.17241](https://arxiv.org/abs/2406.17241) matched on other terms.

**Registered reports and negative-result venues**
- Registered-report tracks found are in software engineering: [ICSME 2026](https://conf.researchr.org/track/icsme-2026/icsme-2026-registered-reports), [MSR 2026](https://2026.msrconf.org/track/msr-2026-registered-reports), [ECSA 2026](https://conf.researchr.org/home/ecsa-2026). A TMLR registered-report track was not found in this search, although the brief suggested one. Check TMLR's policy page before relying on it.
- Insights from Negative Results in NLP, 7th edition, co-located with EMNLP 2026 in Budapest. Deadlines were 1 June and 25 June 2026, so this cycle has passed. New in 2026: authors nominate the positive-results paper they challenge, for joint sessions. — [CFP](https://insights-workshop.github.io/2026/cfp); [2025 volume](https://aclanthology.org/volumes/2025.insights-1/)
- ICBINB ran at ICLR 2026 on negative results and limits of LLMs (deadline 31 January 2026). — [ICBINB 2026](https://sites.google.com/view/icbinb-2026/submit); [2025 edition](https://sites.google.com/view/icbinb-2025)
- A position paper calls for publishing negative results in ML and proposes concrete measures. — [arXiv:2406.03980](https://arxiv.org/abs/2406.03980)

**Critiques RELIC should address**
- Mirage: single-edit success falls from 96.8% synthetic to 38.5% wild on QAEdit. Causes: context-free prompts, teacher forcing, output truncation that leaks answer length, and token-level match ratio that rewards partial matches of wrong answers. It does not mention substring matching. — [arXiv:2502.11177](https://arxiv.org/html/2502.11177) [bib: yang2025mirage]
- INLAY: an oracle router gains 0.0000 over a one-line static policy in all 9 cells, and abstention wins on 0 of 1,689 queries, because counterfactual benchmarks ask for the post-edit answer and have no negatives. Withholding each query's own edit for half the sample raised headroom to +0.0420. The paper is a single-author preprint and reports bugs found in its own self-audit. — [arXiv:2608.26292](https://arxiv.org/html/2608.26292) [not cited; must-read]
- Inconsistent metrics across the pitfalls literature. — [Findings of EMNLP 2024](https://aclanthology.org/2024.findings-emnlp.550/)
- Pitfalls of knowledge distortion and side effects. — [arXiv:2310.02129](https://arxiv.org/abs/2310.02129)
- Locality metrics do not capture effects beyond the locality set (search excerpt, attribution to the specific paper not confirmed). — [arXiv:2311.05876](https://arxiv.org/pdf/2311.05876)
- Locality is defined inconsistently: token-level agreement in KLOD's EasyEdit-style protocol, exact match in event-level editing. — [KLOD](https://arxiv.org/pdf/2608.27839); [arXiv:2402.13093](https://arxiv.org/pdf/2402.13093). EasyEdit is [bib: wang2024easyedit].
- Domains and models strongly affect locality scores, with no noticeable correlation between efficacy and locality. — [arXiv:2410.16251](https://arxiv.org/pdf/2410.16251)
- Direct generalization as a framing may be too narrow: classical editors look fluent in an in-the-wild chat setting. This pulls against the Mirage reading, and should be noted as an open dispute. — [arXiv:2610.15707](https://arxiv.org/abs/2610.15707)
- Non-canonical tokenizations can bypass localized modifications, and evaluations usually assume canonical tokenization. — [arXiv:2609.29045](https://arxiv.org/abs/2609.29045)
- Sequential editing damages evidence arbitration without changing MMLU. — [arXiv:2609.29587](https://arxiv.org/abs/2609.29587)

### Inferences
- Paper positioning: preregistration is a credibility device, not a novelty claim. The rarer point is the reporting of failed predictions in a subfield whose main critique concerns inflated results. Hofman et al. and van Miltenburg et al. should be cited [neither in refs.bib]. The confirmatory versus exploratory split should be stated per result.
- Prereg entries pinned only in git rely on git history, which authors control. MEMORY.md has a note that prereg tags were unpushed as of 2026-10-27 (possibly stale). A public push or a Zenodo snapshot gives third-party timestamps, as in arXiv:2611.02334. RELIC's "bitwise" repetition and preregistration claims would be stronger with that in place.
- Checklist against Mirage for RELIC, to verify in the paper: instruction-context prompts, autoregressive decoding, natural stop tokens, and a stricter score than match ratio. Scoring claims should also report the size of the change between substring and word-boundary scoring. That number is the citable contribution.
- RELIC's natural near-relation questions are exactly the negatives INLAY says benchmarks lack, so RELIC can cite INLAY as motivation and contribute measured near-relation numbers. This also threatens RELIC if its routing is evaluated only on counterfactual benchmarks: its near-route numbers should stand apart from them.
- Venue: the Insights and ICBINB 2026 cycles have closed. Check the next cycles. A negative-result spin-off on hard-negative mining fits Insights, particularly its nominate-the-positive-paper format, with ALOE as a candidate. Nominating would need care, because ALOE's setting differs.

### Gaps
- Adoption rates of preregistration in ML or NLP: not found in this search.
- TMLR registered-report track: not found. NeurIPS 2026 registered or negative-result tracks: not found.
- Published critique of substring or word-boundary answer scoring in knowledge editing: not found (one arXiv search and one web search, so weak evidence of absence).
- The suggested "Editing Language Model-based Knowledge Graph Embeddings" style evaluation critique was not retrieved or read here.
- The 5 recent preregistered examples were title-screened only, so their quality was not assessed.
