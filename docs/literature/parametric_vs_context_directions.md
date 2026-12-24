# Parametric versus contextual knowledge, and open directions for per-fact stores over frozen LLMs (search date 2026-11-03)

Legend. Evidence depth: (FT) I read passages of the full text; (ABS) arXiv or anthology abstract page only; (SN) search snippet, Hugging Face card or a secondary summary, so check before citing. Citation status: [cited: key] is in paper/refs.bib; everything else is NEW. Most 2025 to 2026 items are preprints unless a venue is given. RELIC numbers come from the task statement and the repository.

## 1. When do models resist or ignore context, and when does a parametric edit beat a note? Are there measurements by model size?

### Takeaway
Models usually follow context, and the failures depend on the task, the entity and how plausible the conflict is. Parametric knowledge has measured wins in only four situations: under pressure or scrutiny, when the content overflows the context window, in long-document or repository knowledge rather than single facts, and when combined with context. On short single-fact updates, the direct comparisons favor retrieval by a wide margin, so the referee's "why not plain RAG?" is already backed by published numbers.

### Cited Findings

**How models treat context**
- Standard taxonomy: context-memory, inter-context and intra-memory conflict (NEW, SN). I did not find a dedicated 2025 or 2026 survey of this topic in this search. — [Xu et al., EMNLP 2024](https://aclanthology.org/2024.emnlp-main.486/)
- Chameleon says the opposite of how a simple summary might read it: "LLMs can be highly receptive to external evidence even when that conflicts with their parametric memory", given coherent evidence, with strong confirmation bias when the evidence partly agrees with memory (ABS). [cited: xie2024chameleon] — [Xie et al., ICLR 2024](https://arxiv.org/abs/2305.13300)
- **Citation check for the paper:** paper/main.tex (Related Work, Retrieval and In-Context Knowledge) cites `longpre2021conflicts,xie2024chameleon` for "models tend to prefer parametric knowledge over conflicting context". Chameleon's main finding does not support that sentence as written. — [paper/main.tex](/home/kael/relic/paper/main.tex)
- ClashEval: over 1,200 questions in six domains, six LLMs including GPT-4o. Models overrode their own correct prior with incorrect retrieved content over 60% of the time. Adoption falls as the error grows and rises as prior confidence falls (ABS, NEW). — [Wu, Wu, Zou, 2404.10198](https://arxiv.org/abs/2404.10198)
- Models rely more on the prior for familiar entities, measured by mutual-information susceptibility scores (ABS, NEW, ACL 2024). — [Du et al., 2404.04633](https://arxiv.org/abs/2404.04633)
- Conflict is task-dependent. The performance drop tracks how much the task relies on knowledge and how plausible the conflict is. Rationales and reiteration push models toward context, which helps context-only tasks and hurts tasks needing parametric knowledge (ABS, NEW, Findings of ACL 2026; the arXiv version was first titled "What Is Seen Cannot Be Unseen"). — [Sun, Bai, Dredze](https://aclanthology.org/2026.findings-acl.202/), [2506.06485](https://arxiv.org/abs/2506.06485)
- Multimodal models lean toward internal knowledge over external evidence in MMKC-Bench (SN, NEW). — [2505.19509](https://huggingface.co/papers/2505.19509)
- Long-context pretraining shifts gradient pressure from feed-forward networks to attention and increases context reliance, so very long training contexts undermine parametric knowledge (ABS, NEW). — [Information Abundance Paradox, 2608.12218](https://arxiv.org/abs/2608.12218)
- The reverse failure exists: knowledge from next-token-prediction editing depends on the preceding context and fails to recall without it, which the authors argue follows from gradient-based optimization (ABS, NEW). — [Context Reliance, 2602.19043](https://arxiv.org/abs/2602.19043)

**Measurements by model size**
- ConflictBank is the only within-family size measurement I found. Memorization ratio "consistently decreases as the parameters increase from 7B to 13B to 70B, with reductions of 5.12% and 6.37%" averaged over three conflict causes. The authors read this as larger models being more susceptible to conflicting knowledge. At 70B the ratios are 7.77%, 3.73% and 9.45% for temporal, semantic and misinformation conflicts under two pieces of evidence (FT, NEW). The arXiv page marks it "under review", so confirm the final venue. — [Su et al., 2408.12076](https://arxiv.org/abs/2408.12076)
- Slocum et al. usually see no large differences between model families at similar sizes for implanted beliefs, with exceptions of about 20% for Gemma and Qwen 3 without reasoning on two metrics (FT, NEW). — [2510.17941](https://arxiv.org/abs/2510.17941)
- Balesni et al. state that how latent two-hop reasoning scales with model size remains unclear (FT, NEW). — [2411.16353](https://arxiv.org/abs/2411.16353)
- BMIKE-53 reports that larger models improve cross-language in-context editing (SN, NEW). — [2406.17764](https://huggingface.co/papers/2406.17764)
- P-RAG's advantage over in-context RAG is reported as "especially obvious for Qwen-1.5B and LLaMA-8B", the same 1.5B base RELIC uses (FT, NEW). The passage I read did not give the size-stratified numbers. — [Su et al., 2501.15915](https://arxiv.org/abs/2501.15915)
- 2606.00570 adds Llama-2-13B and Qwen3-14B checks in appendix tables that I did not read. — [Ren et al.](https://arxiv.org/html/2606.00570)

**Direct comparisons that favor context**
- On DeepSeek-R1-Distill-Llama-8B with zsRE, average over four dimensions (single edit / sequential): SCR retrieval 56.59 / 60.19; ROME 24.75 / 0.25; MEND 25.99 / 0.00; AlphaEdit 22.35 / 24.16; GRACE 13.38 / 15.13; WISE 4.65 / 3.50; pre-edit 6.47. The authors say the retrieval baseline is stronger "across all evaluated conditions" and also that SCR is not a "direct competitor" (FT via summary, NEW; [cited: fang2025alphaedit, hartvigsen2023grace, wang2024wise] for the methods). — [Ren et al., 2606.00570, May 2026](https://arxiv.org/html/2606.00570)
- SCR against ten editing methods across reliability, generalization, locality and portability; the authors report all ten have significant shortcomings (ABS, NEW; marked as a JACM-format preprint, venue not confirmed). — [He, Song, Sun, 2503.05212](https://arxiv.org/abs/2503.05212)
- Repeated edits: in-context IKE and ICE stay fairly stable while parameter methods damage new and original knowledge (SN, NEW). [cited: zheng2023ike] — [2505.18690](https://arxiv.org/abs/2505.18690)
- Cross-language multi-hop: FT, ROME and MEMIT perform significantly worse than in-context methods (SN, NEW). — [2407.10275](https://arxiv.org/pdf/2407.10275)
- Conflicting result: EditCoT reports RAG methods performing worst in its comparisons, partly because they seldom address parametric-context conflict (SN, NEW). The disagreement with SCR probably reflects how the retrieval baseline is built, which I did not check. — [EMNLP 2025](https://aclanthology.org/2025.emnlp-main.540.pdf)

**Measured cases where parametric beats, or adds to, context**
- *Pressure and scrutiny (the strongest evidence).* Slocum et al. on Llama 3 70B with 24 false facts compare base, system prompt, mechanistic edit and synthetic document finetuning (SDF). The result is more nuanced than the abstract's "simple prompting ... fail[s]". Prompting and SDF both generalize to indirect and agentic tasks, while mechanistic editing does not. Under multi-turn debate "SDF models maintain their implanted beliefs while prompted models often abandon them", and an adversarial system prompt "substantially" lowers belief in prompted models with minimal effect on SDF (FT, NEW). — [2510.17941](https://arxiv.org/abs/2510.17941)
- *Thinking does not undo it.* Scaling thinking tokens on an SDF-tuned Qwen3-32B produced no consistent reduction in belief (FT). Secondary summaries give nearly 100% implanted belief on downstream tasks for plausible facts against about 25% for mechanistic editing (SN). — [2510.17941](https://arxiv.org/abs/2510.17941), [summary](https://aisafetyfrontier.substack.com/p/paper-highlights-of-october-2025?open=false)
- *The cost and the limit of that win.* The main runs use 40,000 documents, or 20M tokens, per domain at about $16 to $80 in generation. Alignment typically emerges between 2K and 10K documents. Rank-1 adapters work but need far more training (10 epochs). Facts contradicting basic world knowledge stay brittle, and an agent reading contradictory web results overrides the implanted belief most strongly (FT). — [2510.17941](https://arxiv.org/abs/2510.17941)
- *Window overflow.* Doc-to-LoRA stays near-perfect on needle-in-a-haystack to about 40K tokens where the base model's 8K window fails. On quality it does not beat context: about 83.5% of the full-context upper bound on SQuAD (SN via project page, NEW). — [Sakana page](https://pub.sakana.ai/doc-to-lora/), [2602.15902](https://arxiv.org/abs/2602.15902)
- *Repository knowledge.* Cross-repo exact match: Code2LoRA-Static 63.8%, RAG (k=3) 39.7%, dependency-resolved context 48.2%, pretrained 45.7%. Assertion completion in Python on Qwen2.5-Coder-1.5B only (FT via summary, NEW). — [2606.06492](https://arxiv.org/abs/2606.06492)
- *Off-target damage.* On Llama-2-7B with 117 news documents, RAG caused more degradation on control tasks than parametric injection (apart from one parametric variant); document-level RAG matched the oracle on in-domain questions (FT via summary, NEW). — [Abonizio et al., 2508.06178](https://arxiv.org/abs/2508.06178)
- *Combining.* DyPRAG-Combine gives the best results in-distribution and out-of-distribution and reduces "RAG hallucination" by injecting parameters first; the authors attribute that hallucination to the lack of matching parametric knowledge (FT, NEW). — [Tan et al., 2503.23895](https://arxiv.org/abs/2503.23895)

**Context-faithfulness steering, the second rival to the adapter tier**
- JuICE (ICML 2025 spotlight): test-time attention intervention steering toward memory or context, across 11 datasets and 6 architectures (ABS, NEW). — [2503.10996](https://arxiv.org/abs/2503.10996)
- SpARE (NAACL 2025): pre-trained SAE features with no training; +10% over representation-engineering and +15% over contrastive decoding (FT, NEW). — [2410.15999](https://arxiv.org/abs/2410.15999)
- CK-PLUG: one parameter moves memory recall on Llama3-8B between 9.9% and 71.9% against a 42.1% baseline (ABS, NEW). — [2503.15888](https://arxiv.org/abs/2503.15888)
- Others (SN, NEW): [PIP-KAG, 2502.15543](https://huggingface.co/papers/2502.15543), [FaithfulRAG, 2506.08938](https://huggingface.co/papers/2506.08938), [CLEAR, 2510.12460](https://huggingface.co/papers/2510.12460), [Faithfulness-QA, 2604.25313](https://huggingface.co/papers/2604.25313).

### Inferences
- RELIC's fall from 21% at 1.5B to 11% at 3B and 8.8% at 7B agrees in direction with ConflictBank. The 3.4% at 0.5B does not fit a simple size trend. One hypothesis is that a very small model has weak priors on many entities, so a note wins easily, which would match Du et al.'s familiarity effect. A cheap test is to regress note failure on the base model's prior confidence for the fact.
- RELIC's "needs an adapter" share mixes at least three causes: prior conflict, failure to copy under paraphrase, and failures tied to the note's wording. ConflictBank's memorization ratio measures only the first. Comparing the two numbers directly would be unsound.
- Slocum's win for parameters came with thousands of documents per fact. RELIC's adapters train on few pairs, so they may behave more like "mechanistic editing" than SDF. It is an open question which side of that line they fall on, and it decides the case for adapters on large models.
- The referee's strongest version is "RAG plus a better note plus faithfulness steering", not plain RAG. The adapter margin should be measured against that.

### Gaps
- A published fit of "share of facts needing parametric storage" against model size: not found in this search. RELIC's sweep may be new here.
- A within-family conflict measurement below 7B or on Qwen2.5 sizes: not found in this search.
- P-RAG's size-stratified numbers and the 13B and 14B appendix of 2606.00570 were not read.

## 2. What are adapters good for that notes are not? Are there measurements?

### Takeaway
The cost and latency case is real for long documents and weak for a one-sentence note. The robustness case has one strong study, on a much heavier training recipe. I found no direct measurement of adapter against system-prompt note for prompt injection, extraction, tool use or thinking mode, which makes that comparison open ground.

### Cited Findings
- **Latency and memory, long context.** Doc-to-LoRA uses under 50 MB regardless of document length, against 12+ GB of extra memory for a 128K-token haystack; updates take under one second (SN). — [Sakana page](https://pub.sakana.ai/doc-to-lora/)
- **Cost per query.** P-RAG argues offline encoding is small next to online inference cost for long retrieved documents, but also says parametric representations are "substantially larger than plain text" and tied to specific LLMs (FT). — [2501.15915](https://arxiv.org/abs/2501.15915)
- **Prompt token cost on device.** About 0.6 ms per prompt token to first token on iPhone 15 Pro (SN, 2024). — [Apple](https://machinelearning.apple.com/research/introducing-apple-foundation-models)
- **On-device adapters in production.** Apple describes adapters as small collections of weights overlaid on a base model that can be dynamically loaded and swapped; rank-16 adapters are described as tens of MB (SN). I found no published swap latency. — [Apple](https://machinelearning.apple.com/research/introducing-apple-foundation-models)
- **Serving many adapters.** Over 1000 LoRAs, joint compression into a shared basis raises throughput by 1.6x and keeps 80% of base-model throughput (SN from arXiv v2; ICML 2025). — [Compress then Serve, 2407.00066](https://arxiv.org/abs/2407.00066), [ICML poster](https://icml.cc/virtual/2025/poster/46530)
- **Knowledge-store poisoning, a text-store weakness.** PoisonedRAG reaches 90% attack success with five malicious texts per target question in a database of millions (ABS, USENIX Security 2025). — [2402.07867](https://arxiv.org/abs/2402.07867)
- **Prompt injection and fine-tuning, mixed and indirect.** Jatmo claims task-specific fine-tuned models are immune to injection (SN, authors' claim; [2312.17673](https://arxiv.org/pdf/2312.17673)). A PromptSleuth appendix reports a fine-tuned TinyLlama doing significantly worse on new injection styles (SN; [2508.20890](https://arxiv.org/pdf/2508.20890)). Neither tests stored facts.
- **Exposure through reasoning.** Leaky Thoughts (EMNLP 2025): on average 24.7% of the time an attacker extracts more private data by attacking the reasoning than the prompt, 49.5% for s1.1. Raising the reasoning budget from 175 to 1050 tokens increases use of a private field in the reasoning by 12.35 points (FT, NEW). — [2506.15674](https://arxiv.org/abs/2506.15674)
- **Multi-hop, evidence against stored facts.** Fine-tuned synthetic facts compose at chance without chain-of-thought on Llama 3 8B and Qwen 2.5 7B, though one-hop and CoT two-hop accuracy are high. The authors report latent two-hop succeeding when facts co-occur in training or in test-time prompts, and when one fact is natural (FT, NEW). — [Balesni et al., 2411.16353](https://arxiv.org/abs/2411.16353)
- **Multi-hop in editing.** Passage-level editors can recall a passage but cannot answer atomic questions or compose its facts (ABS, NEW). — [2608.11660](https://arxiv.org/abs/2608.11660). Training through multi-step reasoning over stories is a proposed fix (EMNLP 2026, ABS, NEW). — [2602.02028](https://arxiv.org/abs/2602.02028)
- **Reasoning and tool use.** Weight-modifying methods including LoRA break the think/answer format on Vision-R1 (Format Rate 0% for FT, LoRA and WISE) while IKE keeps 85.5%, but IKE's reasoning chain rejects edits under image conflict, 57.2% down to 10.8% (FT via summary, NEW, multimodal only). — [CRANE, 2606.09033](https://arxiv.org/abs/2606.09033)
- **Store privacy and deletion.** Raw-only deletion in agent memory leaves derived summary copies recoverable in about 20% of instances; only a full purge or tombstone redaction reaches zero (ABS, NEW, ICML MemFM 2026 workshop). — [2606.10062](https://arxiv.org/abs/2606.10062)
- **Adapters do not hide what was changed.** On five LLMs and six editing and unlearning techniques, 38.6% of alternative tokenizations recover the pre-edit answer, modified facts are detected at F1 84.2%, and pre-edit answers are reconstructed at 74.5% top-5 from the released model alone (FT, NEW). — [Toketive, 2609.29045](https://arxiv.org/abs/2609.29045)

### Inferences
- A short note is hard to beat on cost. Assuming a 30-token note, Apple's figure gives about 18 ms of extra prompt processing on that phone. Assuming a 100-byte note, RELIC's 373 KB adapter ([README](/home/kael/relic/README.md)) is about 3700 times larger. **The paper should not argue cost or latency for single facts** unless RELIC's own swap timing shows otherwise.
- Prompt exposure is a thinner argument than it looks. RELIC's router already limits a note to one entry per query, so an attacker extracts at most the routed fact. An adapter hides only the note's literal text and any instruction wrapper, and the model still states the fact when asked. The remaining benefit is that no store text enters the reasoning trace or the tool context. That benefit is measurable and needs measuring.
- Poisoning is a matter of write policy, not of tier. RELIC's ledger controls who writes, which applies to a note or an adapter equally.
- Multi-hop looks like a poor place for adapters, and "at most one entry per query" blocks composition anyway. Notes can co-occur in a prompt, and adapters stored separately probably cannot compose.

### Gaps
- Head-to-head system-prompt note against per-fact adapter on injection, extraction, tool-call arguments or thinking mode: not found in this search.
- Adapter swap latency, on device or on GPU, as a published figure: not found in this search.
- Whether Toketive covers adapter or router-based methods: I did not confirm the list of six techniques. MEMIT and fine-tuning appear in the passages I read.

## 3. What is the 2025 to 2026 state of the art in storing or generating per-edit parameters? Which could replace a stored LoRA per fact?

### Takeaway
Generators now work for documents and repositories, but none I found is evaluated on single counterfactual facts with removal. At RELIC's adapter share, stored rank-2 LoRAs are not yet a storage problem, so the reason to adopt a generator would be write latency, not bytes. The lightest realistic pilot is DyPRAG's translator.

### Cited Findings

**Hypernetworks generating adapters**
- Doc-to-LoRA: Perceiver hypernetwork of about 309M parameters over a frozen Gemma-2-2b-it, rank 8 on MLP layers, context-distillation objective. A full meta-training run takes about 5 days on 8 H200 GPUs and must be repeated for each target LLM (FT for cost; SN for the rest, NEW). — [2602.15902](https://arxiv.org/abs/2602.15902)
- Code2LoRA: about 720M trainable parameters on Qwen2.5-Coder-1.5B, rank 16. In-repo it reaches 66.2% against a per-repo LoRA at 64.0%, so it matches stored adapters there. The GRU variant updates an adapter over diffs (FT via summary, NEW). — [2606.06492](https://arxiv.org/abs/2606.06492)
- DyPRAG: a translator of about 4.04M parameters, 7.71 MB, trained from 4,800 samples on Qwen2.5-1.5B, Llama-3.2-1B and Llama-3-8B. On Qwen2.5-1.5B a rank-2 PRAG representation is 3.53M parameters, 6.73 MB in 16-bit, per document (FT, NEW). — [2503.23895](https://arxiv.org/abs/2503.23895)
- HyLoVQA generates per-sample LoRA factors for continual visual QA (SN, NEW). — [2605.22035](https://arxiv.org/pdf/2605.22035)

**Compression and sharing**
- Compress then Serve uses a shared basis plus adapter-specific scaling matrices, with clustering to scale. Adding an adapter by projecting into an existing basis is cheaper but loses performance (SN). — [2407.00066](https://arxiv.org/abs/2407.00066)
- Published results combining shared-basis compression with quantization: not found in this search. A vendor claim of 36 GB to 293 MB for 1,000 adapters is unverified (SN). — [vLoRA](https://www.linkedin.com/company/vlora-dev/)
- RELIC's own: rank 2 with LoRA+ in int8 at 373 KB matches rank 16 at 8.7 MB on 279 fresh facts; shards of 8 to 32 facts lose 5 to 21 points. — [README](/home/kael/relic/README.md)

**Soft prompts and memory tokens**
- PSPEM: prompt encoder and encoding converter, "lifetime" reuse after one training, near-100% edit accuracy on COUNTERFACT per the authors. Venue and independent replication were not found in this search (SN, NEW; noted in prereg entry 113 but not in refs.bib). — [2403.14381](https://arxiv.org/abs/2403.14381v2)
- TokMem (ICLR 2026): one trainable token per procedure over a frozen backbone, tested on 1,000 tasks; it matches or exceeds parameter-efficient fine-tuning with far fewer parameters. It targets procedures, not facts (ABS, NEW). — [2510.00444](https://arxiv.org/abs/2510.00444)
- SITE: task embeddings injected into attention heads, 12 LLMs from 4B to 70B, outperforming few-shot in-context learning (FT, NEW, tasks not facts). — [2507.20906](https://arxiv.org/abs/2507.20906)
- Memory Tokens: a special token can reconstruct original text exactly (SN, NEW). — [2506.15001](https://huggingface.co/papers/2506.15001)
- RECIPE retrieves continuous prompts [cited: chen2024recipe]. RELIC's soft prompt is 30.7 KB, 12 times smaller than the adapter, under test as entry 113. — [prereg](/home/kael/relic/docs/LIVING_MODEL_CONFIRMATORY_PREREG.md)

**Activation steering and SAE edits**
- SAKE: per-edit detector and mapping over a distribution of paraphrases and implications, reported as more robust than ROME and ActAdd (SN, NEW, 2025). — [2503.01751](https://arxiv.org/abs/2503.01751)
- MEGA: attention-residual steering in attributed regions with no weight change, on GPT2-XL and Llama-2-7B; multi-fact editing is left for future work (ABS and SN, NEW). — [2603.20795](https://arxiv.org/abs/2603.20795)
- SAEs can approach reference LoRA performance on AxBench with a supervised feature pipeline. That benchmark is about concept steering, not fact edits (ABS, NEW). — [2605.31183](https://arxiv.org/abs/2605.31183)
- RELIC's own negative: LoReFT at 172 KB reaches the same paraphrase rate, but 82% to 100% of interventions exceed the divergence limit on held-out prompts. [cited: wu2024reft] — [README](/home/kael/relic/README.md)

**Test-time and in-model memory**
- SR-KI (AAAI 2026) injects encoded KBs into the KV cache: up to 40K KBs on a 7B model, over 98% Recall@10 on the best task and above 88% on average, up to 99.75% compression (ABS, NEW). — [2511.06446](https://arxiv.org/abs/2511.06446)
- Titans line follow-ups, frozen or test-time models (SN, NEW): [TransMem, 2607.29032](https://arxiv.org/abs/2607.29032), [LSTMem, 2609.33268](https://huggingface.co/papers/2609.33268), [Delayed Supervision, 2609.32312](https://huggingface.co/papers/2609.32312), [MemoPilot, 2606.08656](https://huggingface.co/papers/2606.08656). Titans and SEAL themselves are [cited: behrouz2025titans, zweiger2025seal].
- A review of post-training adaptation classes activation steering as transient and inference-time, and lists "persistent inference-time adaptation" and "governance-aware post-training workflows" as open (ABS and SN, NEW). — [2608.06246](https://arxiv.org/abs/2608.06246)

### Inferences
All arithmetic here is mine and assumes bf16 hypernetwork weights. RELIC's 373 KB figure is for 1.5B and grows with model width.
- Break-even in stored adapters: Doc-to-LoRA about 0.62 GB, or about 1650 adapters; Code2LoRA about 1.44 GB, or about 3860; DyPRAG's translator 7.71 MB, or about 21.
- At the 8.8% share, 2000 facts need about 176 adapters, roughly 66 MB. Doc-to-LoRA's weights would pay off only near 19,000 facts. **The note tier has already done most of the storage saving.**
- **A generator may keep exact removal.** If the generator is trained on disjoint data and fixed before any fact is stored, as the router already is, the store is only text plus a pure function, and removing the text removes the adapter. Three things break this: GRU-style accumulation as in Code2LoRA-Evo, a shared basis fitted on stored facts, and any online fine-tuning. The same logic applies to Compress then Serve if the basis is fitted on disjoint facts.
- **Context distillation has a blind spot for RELIC's purpose.** A distillation target copies what the model does with the note in context. The facts needing an adapter are the ones where that behavior is wrong, so the teacher is wrong on exactly the target set. Doc-to-LoRA's training objective may therefore fail where RELIC needs it, and a generator would need a direct-answer target.
- Candidate replacements, in order of expected fit:
  1. Soft prompts, already running. The prereg predicts held-out drift may sink them.
  2. A DyPRAG-style translator, as the small pilot.
  3. Fixed-basis projection of rank-2 adapters.
  4. A SAKE-style detector plus mapping. This overlaps the router and carries the ReFT risk.
  5. A Doc-to-LoRA-scale hypernetwork. This is not reasonable on a shared GPU.
- SR-KI and the Titans line have no per-fact removal story that I saw, so they compete on capacity rather than governance.

### Gaps
- Any hypernetwork evaluated on CounterFact or zsRE with single-fact adapters, a locality reading and removal: not found in this search.
- PSPEM's locality and independent results: not found in this search.
- DyPRAG's numbers on short counterfactual statements: not reported in the passages I read, which use retrieved documents.

## 4. Which problems does the field name as unsolved, and which would a removable, ledgered store be uniquely suited to?

### Takeaway
Governance is the opening: verifiable deletion, provenance and rollback are named as open in 2026 agent-memory work, while parametric editing has no answer for them. The honest limit is that a plain text store with a log gets most of this as well. RELIC is distinctive only as a parametric tier that keeps those guarantees, not as a store with removal in general.

### Cited Findings
- **Audit and governance.** A survey of long-term memory security proposes six lifecycle phases including Forget & Rollback, and motivates integrating "provenance, versioning, and policy-aware retention" for auditable recovery under "Verifiable Memory Governance" (ABS, NEW). — [2604.16548](https://arxiv.org/abs/2604.16548)
- A memory survey lists verifiable forgetting and audit logs on its "trustworthy memory" frontier, and describes parametric memory as hard to read directly and costly to update (SN, NEW). — [2512.13564](https://arxiv.org/abs/2512.13564v2)
- Another survey lists deletion requests as an evaluation criterion and learned forgetting as an open challenge (SN, NEW). — [2603.07670](https://arxiv.org/html/2603.07670)
- Deletion fidelity is measured by a Forgetting Residue Score (ABS, NEW). — [2606.10062](https://arxiv.org/abs/2606.10062)
- **Edit forensics.** Modified facts are detectable, and pre-edit answers recoverable, from the released model alone (FT, NEW). — [2609.29045](https://arxiv.org/abs/2609.29045)
- **Editing attacks.** Injected misinformation and bias are hard to defend against (SN, NEW). — [Can Editing LLMs Inject Harm?, 2407.20224](https://huggingface.co/papers/2407.20224). See also [BadEdit, 2403.13355](https://huggingface.co/papers/2403.13355).
- **Multi-hop and ripple effects.** Still named across [CRAFT, 2508.01302](https://huggingface.co/papers/2508.01302), [2602.02028](https://arxiv.org/abs/2602.02028) and [2608.11660](https://arxiv.org/abs/2608.11660). [RippleBench, 2512.04144](https://huggingface.co/papers/2512.04144) measures side effects for unlearning (SN, NEW). Base references are [cited: cohen2024ripple, zhong2023mquake].
- **Cross-language.** A survey names language anisotropy, evaluation coverage and edit scalability as open (EMNLP 2025, ABS, NEW). — [2505.14393](https://arxiv.org/abs/2505.14393). CLM-Bench argues translated benchmarks are biased and builds a native Chinese set of 1,010 pairs (ABS, EACL MME workshop, NEW). — [2601.17397](https://arxiv.org/abs/2601.17397). See also [ECLeKTic, 2502.21228](https://huggingface.co/papers/2502.21228).
- **Long edit sequences.** Distortion is argued to grow linearly with edit count under an idealized regime, offered as "a falsifiable hypothesis" (FT via summary, NEW). — [2606.00570](https://arxiv.org/html/2606.00570). ENCORE reaches 10,000 sequential edits by constraining updates (SN, NEW). — [2502.01636](https://huggingface.co/papers/2502.01636). See also [WikiBigEdit, 2503.05683](https://huggingface.co/papers/2503.05683), [UltraEdit, 2505.14679](https://huggingface.co/papers/2505.14679), and [cited: gupta2024forgetting].
- **Reasoning models.** CRANE states that failure modes on reasoning multimodal models "have not been systematically studied", with a taxonomy of structural collapse, cognitive dissonance and shallow internalization (FT via summary, its own claim, NEW). — [2606.09033](https://arxiv.org/abs/2606.09033). CoT2Edit (ACL 2026) trains editing through reasoning (ABS, NEW). — [2604.05540](https://arxiv.org/abs/2604.05540)
- **Multimodal.** [MMKE-Bench, 2502.19870](https://huggingface.co/papers/2502.19870) (SN, NEW). RELIC's refs.bib already has [cited: qwen2025qwen3vl].
- **Evaluation itself.** Existing locality metrics correlate weakly with specificity regularizers and lack sensitivity (ABS, NEW). — [2601.17343](https://arxiv.org/abs/2601.17343). Mirage is [cited: yang2025mirage].
- **Scope dispute.** 2601.17343 treats inference-time editors as RAG systems rather than model editing (SN), and 2606.00570 does not treat retrieval as a direct competitor. — [2601.17343](https://arxiv.org/pdf/2601.17343)

### Inferences
| Open problem | Fit for a removable, ledgered store | Reason |
|---|---|---|
| Audit of who wrote what, verified deletion | **Strong** against editing, weaker against RAG | Bitwise removal and one-entry attribution follow from the structure, but a text store with a log has them too |
| Forensics after removal | **Strong**, cheap to show | After removal the served model is the base model, so a Toketive-style detector should find nothing by construction. This needs a run, because caches and routers can leak |
| Reasoning models | **Good**, and open | A per-tier map of format break, chain rejection and paraphrase on text models looks unclaimed |
| Long sequences | Structural, but not distinctive | Entries do not interact in the weights, and RAG has the same property |
| Cross-language | Moderate | Interesting because the router and the note may fail in different ways; Turkish is an available native test bed |
| Multi-hop | **Poor** | Serving one entry per query prevents composition, and stored facts compose at chance without CoT |
| Multimodal | Poor for now | Large extension with no current RELIC data |

### Gaps
- A dedicated 2026 knowledge-editing survey: not found in this search. The latest overviews I found are the pre-2026 surveys [2310.16218](https://arxiv.org/abs/2310.16218) and [2406.01436](https://arxiv.org/abs/2406.01436), plus the [2608.06246](https://arxiv.org/abs/2608.06246) taxonomy.
- A knowledge-editing system with a ledger or cryptographic provenance of edit authorship: not found in this search. Memory notes mention that adapter shards exist in the unlearning literature, so limit any priority claim to what was searched.
- A Turkish knowledge-editing benchmark: not found in this search. I did not confirm whether BMIKE-53's 53 languages include Turkish.

## 5. Which venues and tracks fit a mix of negative and positive results, and what do they require?

### Takeaway
TMLR is the best fit on stated criteria and has no deadline. ACL 2027 through the January 2027 ARR cycle is the conference route. A short negative-result paper on one finding suits Insights or ICBINB, if 2027 editions appear. Most of the late-2026 deadlines have passed.

### Cited Findings
- **TMLR.** Rolling submission, "technical correctness over subjective significance", double-blind on OpenReview, no fixed length, arXiv allowed, reproducibility material encouraged. Its official pages do not mention negative results. A third-party guide lists them as a paper type, which I could not confirm officially. — [TMLR](https://jmlr.org/tmlr/), [author guide](https://jmlr.org/tmlr/author-guide.html), [third-party guide](https://manusights.com/blog/transactions-on-machine-learning-research-submission-guide)
- **ACL Rolling Review.** 2026 cycles closed on 16 March, 25 May, 3 August and 12 October. NAACL 2027 and COLING 2027 commitment is 23 December 2026 and requires a paper already in the 12 October cycle. EACL 2027's last cycle was 3 August. ACL 2027's final submission is listed as January 2027, day not given. — [ARR dates](https://aclrollingreview.org/dates)
- **ACL 2027.** Kyoto, 17 to 22 August 2027, per secondary listings. — [listing](https://www.opencurious.com/ai-conference-deadlines/acl-2027)
- **Insights from Negative Results in NLP.** The 2026 edition was at EMNLP in Budapest on 29 October. Up to 4 pages in ACL format, or 1 to 2 page non-archival abstracts; direct or ARR commitment. Its scope covers trivial baselines that perform suspiciously well, reasonable techniques that fail with an explanation, ablations and flawed metrics. The organizers place the burden of proof on the author that something truly does not work rather than being a bug. A 2027 call was not found in this search. — [2026 CFP](https://insights-workshop.github.io/2026/cfp), [scope](https://www.aclweb.org/portal/node/5984)
- **ICBINB at ICLR.** The 2026 edition was "Where Large Language Models need to improve". A 2027 edition was not found in this search. ICLR 2027's workshop list is due 29 November 2026, with a suggested contribution deadline of 1 February 2027 and acceptance notification by 26 February. — [ICBINB 2026](https://iclr.cc/virtual/2026/workshop/10000772), [ICLR 2027 workshops](https://iclr.cc/Conferences/2027/CallForWorkshops)
- **ICLR 2027 main track.** The full paper deadline of 25 September 2026 has passed. Location sources conflict: Brazil, California, and San Francisco on the official workshop page, which also shows a 2026 date that looks like a typo. — [dates](https://iclr.cc/Conferences/2027/Dates), [aggregator](https://mldeadlines.com/conference/iclr-2027/)
- **Memory and multilingual workshops exist.** ICML MemFM 2026 took 4-page papers ([2606.10062](https://arxiv.org/abs/2606.10062)), and EACL had an MME workshop ([2601.17397](https://arxiv.org/abs/2601.17397)). Their 2027 editions were not checked.
- **Position support for negative results.** — [Embracing Negative Results in ML, 2406.03980](https://arxiv.org/pdf/2406.03980)

### Inferences
- The paper currently uses IEEEtran journal format with named authors. TMLR and ARR both need anonymized manuscripts, so a public repository and named preregistration tags need handling under each venue's anonymity rule. Check this before pushing tags.
- The preregistration record suits TMLR's correctness criterion and is a real differentiator among editing papers. I found no editing paper in this search with a comparable preregistered ledger, but I did not search for this specifically.
- A split could work: the main system paper to TMLR or ACL 2027, and one tightly explained negative (for example shards, or ReFT's held-out drift) to Insights if a 2027 edition opens. Check dual-submission rules, because overlap with the main paper could block it.

### Gaps
- COLM 2027 dates, IEEE TASLP or TAI scope and fit, and MLRC 2027: not found in this search.
- A registered-reports track at an ML or NLP venue: not found in this search, and only lightly searched.
- The exact January 2027 ARR date: not listed on the page I read.

## 6. Where could RELIC become distinctive? (the objective)

### Takeaway
Do not argue that adapters beat notes in general; the literature will not support it. The defensible position is: **a store that serves facts by the cheapest tier that holds up, with the same removal and audit guarantees across tiers, plus the first measurement of what each tier survives (pressure, reasoning, exposure) as model size grows.** The first experiment should try to kill the adapter tier, since a referee will otherwise do that on paper.

### Cited Findings
- The pressure gap between weights and prompts is measured on false-belief implantation with heavy SDF, not on per-fact adapters. — [2510.17941](https://arxiv.org/abs/2510.17941)
- Context-side fixes exist that RELIC's note may not yet use: rationales and reiteration ([2506.06485](https://arxiv.org/abs/2506.06485)), many-shot prompting ([2510.17941](https://arxiv.org/abs/2510.17941)), and steering ([2503.10996](https://arxiv.org/abs/2503.10996), [2410.15999](https://arxiv.org/abs/2410.15999), [2503.15888](https://arxiv.org/abs/2503.15888)). The LessWrong replication suggests few-shot examples may act as an instruction to pretend (SN). — [replication](https://www.lesswrong.com/posts/5G46ooS85ihDxtBvm/how-can-you-tell-if-you-ve-instilled-a-false-belief-in-your)
- Combining parameters and context gave the best results in DyPRAG, which fits RELIC's "both" tier. — [2503.23895](https://arxiv.org/abs/2503.23895)
- Governance is named as open in 2026. — [2604.16548](https://arxiv.org/abs/2604.16548), [2606.10062](https://arxiv.org/abs/2606.10062), [2608.06246](https://arxiv.org/abs/2608.06246)

### Inferences
All proposals below are mine and untested. Each would need a prereg entry before running, per the house rule. Ranked by value for the open weakness against cost:

1. **Rescue test (do first).** Take the facts needing an adapter at 1.5B, 3B and 7B. Serve them with reiteration, rationale, few-shot and one steering method fixed before any fact is stored. Report what share still fails.
   - Kills the adapter case on large models if: the 7B share falls to about the level of noise.
   - Strengthens the case if: a stable residual remains, which is then a clean definition of "note-resistant facts".
   - Cost: note variants need only inference. Steering needs SAEs or head selection per model.
2. **Belief depth per tier.** Apply Slocum's protocol (adversarial system prompt, multi-turn debate, thinking budget, indirect downstream tasks) to note, adapter and both, at 1.5B and 7B.
   - Supports adapters on large models if: adapter or both holds under pressure where the note collapses. This is the best available answer to "why not RAG?".
   - Fails if: RELIC's few-pair adapters collapse as mechanistic editing did. That is publishable as a limit, and it points to more varied training pairs.
3. **Reasoning map.** Replicate CRANE's three failure modes on text with a thinking-capable model across the tiers, adding Leaky Thoughts' count of stored text appearing in the reasoning. CRANE's 0% format rate for LoRA is a specific claim to test against RELIC's KL-anchored adapters.
4. **Removal forensics.** Run a Toketive-style detector and a residue score on the store before and after removal, against a weight editor and a RAG store with derived summaries.
   - Expected: residue zero after removal. A nonzero value would be a real bug worth finding.
   - This is the cheapest strong figure for the governance claim. It also covers router behavior under alternative tokenizations, which needs its own threat model because hosted serving works from strings.
5. **Exposure threat model.** Extraction and indirect injection against note, adapter-only and both, including tool-call contexts, in one table. The prediction above says the gap may be small because of the router, and the honest result is worth reporting either way.
6. **Generator pilot.** A DyPRAG-style translator at rank 2 on Qwen2.5-1.5B, trained on disjoint facts with a direct-answer target rather than distillation, with removal checked. Run it only after 1 and 2, because the storage arithmetic gives no urgency.
7. **Native Turkish set, modest.** A small native set in the CLM-Bench style, through router and note. Novelty appears available, but it does not address the main weakness, and it needs human labelling.

Suggested framing for the paper's answer to the referee: when the note suffices, RELIC is RAG with a router and a ledger, and that is the right outcome. The adapter tier earns its place only on the measured residual from proposal 1 and the measured pressure gap from proposal 2. If both vanish on large models, the paper should say so and recommend adapters only for the model sizes where they still pay.

Paper edit to consider: fix the Chameleon citation sentence in Related Work (see question 1).

### Gaps
- None of proposals 1 to 7 has a direct precedent I could find on per-fact adapters, but this was one search session of about 20 tool rounds, not a systematic review.
- Whether RELIC's existing note wording already includes reiteration-style elements beyond its "explicit instruction" was not checked in detail.
- Results of the soft-prompt entry (SS113) were not read, so proposal 6's ordering may change once they are in.
