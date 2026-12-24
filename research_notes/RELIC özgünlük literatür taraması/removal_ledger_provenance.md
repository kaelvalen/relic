# Exact removal, revocable edits, duplicate writes and provenance for LLM knowledge stores and adapters (through November 2026)

Citation status against `paper/refs.bib`: **[cited]** means the paper already cites the work, **[not cited]** means a key was not found in the bibliography. Search date: 2026-11-03.

## Overall: how novel are the removal, ledger and attribution claims?

### Takeaway
The mechanism of each claim has prior or concurrent art, and SoLA (March 2026, not cited) is the critical omission because it stores one LoRA per edit, routes by stored keys, revokes by deleting a key, and claims to be first. What remains defensible is narrower: a hash-level identity with a proof, aggregate measurement of removal, and evidence that duplicate writes break removal in a per-fact adapter store and that a write-time rule repairs it. None of those narrower items was found in this search.

### Cited Findings
| RELIC claim | Closest work | What that work delivers | Not found in that work |
|---|---|---|---|
| Removal restores serving state exactly | [SoLA, 2603.11239](https://arxiv.org/html/2603.11239v1) [not cited] | Deleting a key restores base behaviour; shown on five zsRE examples in Table 3 | Hash or bitwise claim, aggregate rate, duplicate handling |
| Removal restores state, bitwise wording | [Unlearning at Scale, 2508.12220](https://arxiv.org/html/2508.12220) [not cited] | Bit-identical model and optimizer state, by replay of a recorded training run | Facts or edits as the unit; it removes training examples, and only one-shot deletion was tested |
| Routing unaffected by removal | [SoLA](https://arxiv.org/html/2603.11239v1), [GRIP, 2601.16905](https://arxiv.org/abs/2601.16905) [cited] | SoLA stores keys with no router network; GRIP reports over 95% routing stability for trained MoE routers | A locality proposition for removal |
| One-at-a-time edit removal, measured | [Jiang et al., 2609.02091](https://arxiv.org/html/2609.02091) [not cited] | Reverses selected facts and reports agreement on reversed and remaining sets | Exact restoration, which it does not claim |
| Slots: one live value per fact | [OneEdit, 2409.07497](https://ar5iv.labs.arxiv.org/html/2409.07497) [not cited] | Coverage conflicts, "at most one edit", rollback of the earlier edit | Any measure of removal correctness after duplicate writes |
| Attribution of an answer to one entry | [EngramEdit, 2610.10533](https://arxiv.org/html/2610.10533) [not cited], [DEED, 2405.02765](https://arxiv.org/abs/2405.02765) [not cited] | Batch-level usage map; binary edited or unedited classifier | Per-answer attribution to one stored edit |
| "Transactional" | [MemTxn, 2607.27834](https://arxiv.org/html/2607.27834), [MemTX, 2607.23929](https://arxiv.org/html/2607.23929), [ACID-Agent, 2608.13900](https://arxiv.org/html/2608.13900v1) [none cited] | Transaction semantics for text and graph agent memory | Transactions over weights or adapters |

### Inferences
- **Removal: mechanism not novel, proof and measurement probably are.** A safe claim is "per-fact removal with a proved hash identity and aggregate return-to-base rates". "First revocable editing" is not available, and SoLA claims that itself.
- **Ledger: semantics not novel, the finding probably is.** The one-value-per-fact rule goes back to OneEdit (2024). The novel part is the empirical link: duplicates lowered return to base (0.84) and slots raised it (1.00). This search found no knowledge-editing paper measuring that.
- **Attribution: weakest novelty as a claim, because it follows by construction.** It is still uncommon as a measured property. Word it as a consequence of the design, not a contribution in itself.
- **Must-cite additions:** SoLA, OneEdit, SISA-A, APA, Jiang et al., Youssef et al., Cooper et al., and at least one of MemTxn or MemTX, given the paper's title.
- **Three wording risks in the paper, found while comparing:**
  - `paper/main.tex:210` says the router "has no state that depends on the stored facts". The keys and the longest-stored-subject index are such state, as the proof of Proposition `prop:locality` itself uses. `main.tex:889` is more accurate ("parameters"). Suggest "no trained state".
  - Proposition `prop:identity` (`main.tex:283`) is stated for a fact added as a new entry. The slot path can replace an entry (`main.tex:436`), so revoking after a replacement does not return to the state before that write, because the replaced fact is gone. This is correct behaviour, but outside the proposition. MemTxn restores a saved preimage, so a reviewer could draw the contrast.
  - `main.tex:224` says attribution "reduces to reading the router's decision". The algorithm stores `δ=∅` when the base model already gives the answer (`main.tex:431`). The router would name such an entry, while the leave-one-out test at `main.tex:415` would not attribute the answer to it.

### Gaps
- **Retrieval limits.** Page reads went through a summarising model, so quoted strings and table readings are second-hand. PDFs did not parse and no PDF text tool is installed, so HTML versions were used where available. Hand-check SoLA Table 3 before relying on the "no aggregate numbers" reading, since that comparison carries most of the weight.
- **Forward citations are incomplete.** Semantic Scholar returned rate-limit errors. OpenAlex listed 8 works citing APA, 13 citing SISA-A and 0 citing SoLA, and those counts look too low to be exhaustive.

## Which works give an exact, structural or certified removal guarantee for LLM knowledge, rather than approximate unlearning?

### Takeaway
Exact or structural guarantees exist for training examples (SISA-A, APA, ERASE, state-exact replay) and, from 2026, for individual edits (SoLA), but most rest on construction, not on a measured check. Weight-level reversal is approximate and says so. This search found no work other than RELIC that combines a hash-level identity with per-fact edit removal.

### Cited Findings
**Sharded and adapter-based exact unlearning**
- SISA-A trains adapters only, about 1-5% of parameters, in five shards. It claims the model "forgets" the request, gives no formal proof or direct forgetting test, and uses majority voting across all shards at inference. Retraining took about 145 s against about 1750 s on QQP at 0.80 against 0.82 accuracy — [Kumar et al., 2212.09573](https://ar5iv.labs.arxiv.org/html/2212.09573) [not cited]
- APA gives each shard an adapter and retrains only affected ones. Exactness is by construction, and it states of removal completeness that "we do not consider this aspect for evaluation". Default is K=4 shards — [Hu et al., 2404.10327](https://arxiv.org/html/2404.10327) [not cited]
- APA's aggregation needs validation neighbours and per-adapter errors at serving time, and the paper does not say whether these are recomputed after unlearning — [APA](https://arxiv.org/html/2404.10327)
- ERASE replaces fine-tuning with in-context learning selected by quantized k-means, giving effectively constant-time exact unlearning of examples; ICML 2025 — [Muresanu et al., 2402.00751](https://arxiv.org/abs/2402.00751), [PMLR](https://proceedings.mlr.press/v267/muresanu25a.html) [not cited]
- UnReL, "Efficient Exact LLM Unlearning via Targeted Relearning", appears among APA's citing works in OpenAlex; its contents were not read — [DOI](https://doi.org/10.1007/978-3-032-37976-4_30) [not cited]

**Bitwise and certified**
- State-exact deletion requires bit-identical model state plus matching optimizer hashes, relative to a declared counterfactual and not to retraining on retained data. It must be prospective, was shown single-GPU with one-shot deletion, was not cheaper for dispersed requests (3,136 s against 3,183 s), and disclaims any GDPR Article 17 claim. Single-author preprint — [2508.12220](https://arxiv.org/html/2508.12220) [not cited]
- DP2Unlearning gives an ε-based guarantee from training on differentially private text, at about half the cost of retraining, and treats retraining as the exact gold standard — [2504.13774](https://arxiv.org/abs/2504.13774) [not cited]

**Router-constrained unlearning, still approximate**
- GRIP projects router gradients into an expert-specific null-space and reports over 95% routing stability, with a guarantee of routing preservation claimed by its authors and not checked here — [2601.16905](https://arxiv.org/abs/2601.16905) [cited]
- SEUF targets the most engaged experts and adds a router anchor loss; GRIP's authors describe this as soft regularisation that risks incomplete forgetting — [2411.18797](https://arxiv.org/abs/2411.18797v2) [cited]

**Reversible and revocable editing**
- SoLA gives each edit a frozen LoRA module with a key, routes by distance to stored keys inside the first edited layer, and says removing a key "restores model's original behavior". It also says rollback is "the first to be achieved in existing literature" — [Luo et al., 2603.11239](https://arxiv.org/html/2603.11239v1) [not cited]
- SoLA's venue is unconfirmed: a third-party index lists a submission to ICLR 2026, while the arXiv keyword line reads ICML — [index](https://lacuna.tiptreesystems.com/work/reversible-lifelong-model-editing-via-semantic-routing-based-lora/wrk_ef12c199ef30f4d548690e8a9f625191), [arXiv](https://arxiv.org/html/2603.11239v1)
- Youssef et al. reverse up to 94% of edits from the weights alone, without edit information; ICLR 2026 — [2505.20819](https://arxiv.org/abs/2505.20819) [not cited]
- Caddeo et al. compare ROME and MEMIT across original, edited and reverted states, reporting minimal perplexity variation and rare ROME collapses. Numbers were not available in what could be read — [Applied Sciences 2026](https://www.citedrive.com/en/discovery/on-reversibility-as-language-model-behavioral-property-in-parametric-knowledge-editing/) [not cited]
- Exposing the Illusion of Erasure: edits suppress and do not delete, with context-guided white-box extraction of old facts above 85% across ROME, MEMIT, MEND and FT-L. Preprint — [Basani and Chhabra, 2606.23276](https://arxiv.org/html/2606.23276v2) [not cited]

**Surveys**
- A 2026 LLM unlearning survey names only SISA as an exact-style method, calls SISA-style approaches "rarely practical for modern LLMs", and does not mention rollback — [Lizzo and Heck, 2601.13264](https://arxiv.org/html/2601.13264) [not cited]

### Inferences
- `main.tex:205` ("approximate in general") holds, but its related work jumps from SISA to approximate methods. SISA-A and APA sit directly between them and match the shard pilot.
- RELIC's shard pilot appears to differ from both by selecting one shard with a router instead of voting (SISA-A) or aggregating (APA). That is the distinct point to state.
- A likely reviewer objection is that APA's aggregation state may depend on data subject to removal. RELIC's fixed keys avoid a trained dependency, which gives a concrete contrast, though APA leaves this point unspecified and does not assert it either way.
- The Illusion of Erasure result favours separate-entry designs: the base weights are never changed, so nothing is suppressed in them. This is my reading; that paper did not test adapter stores.

### Gaps
- SoLA's behaviour for a near-neighbour query after key removal was not found. Nearest-key routing could send it to another key, which is the case Proposition `prop:locality` handles for RELIC.
- Caddeo's full text returned HTTP 403, and an early search summary ("only partly restores") conflicts with a later one ("stable and reversible"). Read the [PDF](https://iris.unica.it/retrieve/46f6cb51-6b8f-4c48-a783-96189c10d76a/applsci-16-06567.pdf) before citing a position.

## Does any knowledge editing method support removal of one edit from a sequence, and does anyone measure it? What about duplicate edits, write-time deduplication and memory-update semantics?

### Takeaway
One-edit removal is supported by SoLA and measured approximately by Jiang et al., and RetractBench has it scheduled for November to December 2026, so this gap is closing now. Handling repeated edits at write time is established in OneEdit and in agent memory. This search did not find anyone measuring how duplicate writes affect removal correctness in an edit or adapter store; the nearest finding is agent-memory work on deletion defeated by copies.

### Cited Findings
**Removal of one edit**
- SoLA: Table 3 shows five zsRE examples, four deleted and one retained. The claim of no interference with other edits rests on the retained row, with no aggregate rate — [2603.11239](https://arxiv.org/html/2603.11239v1)
- Jiang et al. reverse one fact at a time or 50 at once, assuming no original model or edit history. On GPT2-XL with ROME Reverse-50, agreement on reversed facts reaches 96% (KL 0.022) and on remaining facts falls to 74%, below the re-edit baseline's 85%. It states outputs "should become similar" to the original — [2609.02091](https://arxiv.org/html/2609.02091)
- RetractBench reports author notes that SVD undo on 100 ROME edits gives exact revocation of 1/100, and a counter-edit restores the fact on 99% of prompts while matching base on only 1%. These figures are unreviewed — [capnknives/retractbench](https://github.com/capnknives/retractbench)
- RetractBench lists one-from-sequence removal for GRACE as planned for November to December 2026, and MEMIT and AlphaEdit for December 2026 to January 2027, with LoRA planned. Its main criterion is whether every output matches the unedited model — [capnknives/retractbench](https://github.com/capnknives/retractbench)
- EngramEdit adds solved updates into shared embeddings with no separate per-edit record and describes no rollback; a typical recent editor in this respect — [2610.10533](https://arxiv.org/html/2610.10533)

**Repeated and conflicting edits in knowledge editing**
- Pitfalls of Knowledge Editing argues repeated updates should leave only the latest value, while existing methods can retain traces of earlier edits (search summary, full text not read) — [2310.02129](https://arxiv.org/pdf/2310.02129) [not cited]
- OneEdit defines coverage conflicts (same subject and relation, different object) and reverse conflicts, and says it performs "at most one edit" and takes no model action if the triple already exists. Rollback subtracts stored edit parameters. The paper asserts removal without showing that weights match, and calls itself a prototype — [2409.07497](https://ar5iv.labs.arxiv.org/html/2409.07497)
- MEMIT-Merge reports efficacy drops when a batch holds several edits of one subject, and merges their value computation (search summary only) — [2502.07322](https://arxiv.org/abs/2502.07322) [not cited]
- An unlearning-based approach to conflict-free editing exists at NAACL 2025; the PDF did not parse and it was not read — [ACL Anthology](https://aclanthology.org/2025.naacl-long.325.pdf)

**Agent memory**
- Mem0 chooses among ADD, UPDATE, DELETE and NOOP by prompted tool calls; the graph variant marks relationships invalid instead of removing them. These details come from secondary reviews, as only the abstract was read — [arXiv](https://arxiv.org/abs/2504.19413), [review](https://www.themoonlight.io/review/mem0-building-production-ready-ai-agents-with-scalable-long-term-memory) [not cited]
- Zep's documentation says it deduplicates entities and that new data invalidates old facts, which keep valid and invalid dates. This is vendor documentation — [Zep docs](https://help.getzep.com/mem0-to-zep), [paper](https://arxiv.org/abs/2501.13956) [not cited]
- Letta leaves merge decisions to the agent, according to a vendor blog — [Hindsight](https://hindsight.vectorize.io/blog/2026/05/21/agent-memory-consolidation). MemGPT itself is [cited] in the paper.
- TOKI expresses last-writer-wins, evidence-weighted merge, await-confirmation and per-rule policy as bitemporal operators; losers are closed in system time and kept in audit rows, and GDPR-preserving time travel is listed as open — [2606.06240](https://arxiv.org/html/2606.06240) [not cited]
- MemTX supersedes by source authority and quarantines equal-authority conflicts, with no duplicate detection described — [2607.23929](https://arxiv.org/html/2607.23929)
- MemTxn treats exact or Jaccard-equivalent values as non-conflicting, and does not explicitly address duplicates — [2607.27834](https://arxiv.org/html/2607.27834)
- MemConflict finds six memory systems degrade with longer histories and larger conflict distances (abstract only) — [2605.20926](https://arxiv.org/abs/2605.20926) [not cited]

**Deletion defeated by copies**
- Deleted Is Not Forgotten: about 93% of deleted facts become recoverable within five routine sessions, 85% of those written back to the store. Channels include restored checkpoints (92%), tool artifacts (77%) and peer-agent copies (71%). NeurIPS 2026 workshop pilot — [Lu](https://neurips.cc/virtual/2026/176972) [not cited]
- Bemula: 135 forget requests across six systems, and "no system passes more than 1.5%" end to end — [Xie et al., 2610.18052](https://arxiv.org/abs/2610.18052) [not cited]
- Auditable Deletion from Addressable Memory uses a frozen Gemma 3 with row exclusion and does not claim equivalence to a rebuild, since a per-record attack could still distinguish the memory. It is close in spirit to RELIC and reaches the opposite outcome on exactness — [Ramesh, 2607.27539](https://arxiv.org/abs/2607.27539) [not cited]

### Inferences
- RELIC's zsRE result (0.84 to 1.00) is the most distinctive ledger evidence and should be framed as a finding about removal under duplicates. Framing it as a new update semantics invites the OneEdit and Mem0 comparison.
- The asymmetric rule (merge at τ, replace above a stricter threshold) was not found in this form. MemTX and TOKI decide by authority or evidence, and OneEdit by exact triple match.
- Revocation in RELIC is per fact, not per write: `main.tex:412` deletes the fact "however many times it was written". That is set semantics with no reference count. It is the right default for erasure and worth stating outright, since a write-level undo would behave differently.
- RetractBench lists LoRA and GRACE as upcoming and judges by output match against base. RELIC could be run on its protocol, and a result there could arrive before or alongside the paper. It could also pre-empt the "aggregate one-edit removal" claim.

### Gaps
- No primary-text confirmation for Mem0, Zep or Letta update behaviour; the first two rest on secondary or vendor text. Read the full papers before quoting.
- GRACE, WISE, LEMoE and ELDER (all [cited]) were not checked for a removal operation or for duplicate handling in this search.
- MEMOIR ([2506.07899](https://arxiv.org/pdf/2506.07899), [not cited]) stores edits in a residual memory with masks, per a search summary. Whether it supports removal was not established.

## Which works provide attribution or provenance of a generated answer to a specific stored edit or adapter, as opposed to retrieval citation or influence functions?

### Takeaway
Not found in this search: a published method that attributes one generated answer to one stored edit or adapter and measures it, other than by implication from routing. Work nearby detects whether a fact was edited, recovers an edit's object from weights, or classifies the source type, and agent-memory work records lineage metadata without testing causation.

### Cited Findings
- DEED classifies a fact as edited or unedited with AdaBoost over hidden states and probabilities; it is a binary task; NAACL 2025 — [Youssef et al., 2405.02765](https://arxiv.org/abs/2405.02765)
- Tracing infers the edited object from modified weights with up to 99% accuracy; this traces a weight change and not one answer — [Youssef et al.](https://mlanthology.org/iclr/2026/youssef2026iclr-tracing/)
- A linear probe separates contextual from parametric knowledge at Macro-F1 of about 0.92 to 0.96. It does not name a stored entry — [Brink et al., 2602.22787](https://arxiv.org/html/2602.22787) [not cited]
- EngramEdit keeps a batch-level mapping of edits to embeddings, and reports that over 92% of new errors on unrelated queries involve updated embeddings; there is no per-answer attribution — [2610.10533](https://arxiv.org/html/2610.10533)
- SoLA selects one module per query, which would allow attribution, but attribution was not reported as a claim in what was read — [2603.11239](https://arxiv.org/html/2603.11239v1)
- A provenance survey says each memory write "should carry source and lineage metadata" and treats Contradict and Invalidate as provenance relations — [Wang et al., 2606.04990](https://arxiv.org/html/2606.04990v1) [not cited]
- MemTX repairs along a recorded derivation graph, and its coverage is limited to recorded provenance — [2607.23929](https://arxiv.org/html/2607.23929)
- TOKI keeps merged provenance with an audit row for each loser — [2606.06240](https://arxiv.org/html/2606.06240)
- Influence approaches for monolithic models are already covered — [Koh and Liang](https://arxiv.org/abs/1703.04730), [Grosse et al.](https://arxiv.org/abs/2308.03296) [both cited]

### Inferences
- The strong form of RELIC's claim is the leave-one-out test (`main.tex:415`), since it is causal. Reading the router is only a record of selection. Lead with the test and treat routing as the cheap proxy.
- A reviewer may call this trivial by construction. The reply is the contrast with DEED and the probe: those need classifiers because monolithic edits leave no record.
- The first-version 100% leave-one-out figure covers 100 CounterFact facts (`main.tex:940`). It is worth checking whether it was repeated on the final system.

### Gaps
- SoLA's full text was not searched specifically for the word "attribution" by hand.
- No citation-tracing search was run on leave-one-out attribution for adapters or routed expert models. Work there could exist under other terms.

## Is "transactional" used in this literature for LLM knowledge updates? Who uses the ACID framing, and do they deliver it?

### Takeaway
Yes, and heavily since mid-2026, but for agent memory and agent execution and not for weights or adapters; applying it to adapter stores was not found in this search. Only ACID-Agent claims the full ACID name, and much of its design is unevaluated. The other two systems implement narrower boundaries and state their limits, as RELIC does.

### Cited Findings
- ACID-Agent defines all four properties for data-analysis agents. Its atomicity uses a skill hub described as mostly future vision, and much of the isolation design is proposed. The evaluation is mainly KramaBench task score, with consistency over three runs. Removing failed-step isolation lowers the score by 11.7% — [Sun et al., 2608.13900](https://arxiv.org/html/2608.13900v1) [not cited]
- MemTxn does not cite ACID. "SQLite supplies atomic writes; MemTxn supplies semantic admission, visibility, and compensating recovery". It reports zero failures over 272 recovery runs, and restoration is checked by application-state equality and not hashes — [Cui et al., 2607.27834](https://arxiv.org/html/2607.27834) [not cited]
- MemTxn excludes concurrency control, repeated-fault tolerance and recovery from physical loss from its guarantees, stores text and "leaves model weights unchanged", and keeps versions append-only with no data deletion described — [2607.27834](https://arxiv.org/html/2607.27834)
- MemTX borrows snapshot isolation and five isolation levels but does not claim ACID. It describes no hard delete, and checked 5,530,160 states by bounded enumeration with zero invariant violations — [Li et al., 2607.23929](https://arxiv.org/html/2607.23929) [not cited]
- TOKI maps its contradiction strategies to isolation levels: read-committed, snapshot isolation and serializable — [2606.06240](https://arxiv.org/html/2606.06240)
- RELIC itself limits the term: no isolation between processes, no distributed commit, atomic single-writer only — `paper/main.tex:420`, in tension with "transactions in the database sense" at `main.tex:103`

### Inferences
- The title remains usable but is no longer unique. A database reviewer will likely compare it with MemTxn and MemTX, so `main.tex:103` should carry the same limit as `main.tex:420`.
- These systems keep everything: append-only versions, audit rows, terminal revoked states. RELIC deletes. That difference is real and matters for erasure, and is a stronger contrast than the word "transactional". TOKI lists GDPR-compatible time travel as an open problem, which supports it.
- MemTxn's recovery restores the previous active map including displaced values, while RELIC's revoke after a slot replacement does not. A reader who expects rollback may assume the former.

### Gaps
- Not found in this search: ACID or transaction framing for weight editing or adapter stores. The search was short, and terms such as "versioned model", "model commit" or Git-Theta-style versioning (`kandpal2023gittheta`, [cited]) were not followed up.
- SagaLLM and other agent-transaction work was not checked.

## Do regulators or standards drive work framing per-fact removal as compliance? What do critics say about whether removing an adapter counts as erasure if it was trained on sensitive data?

### Takeaway
GDPR erasure is a common motivation, and the EDPB treats model anonymity and erasure as things to test, but no regulator text found requires or endorses per-fact removal. Nothing found ties it to the EU AI Act. No source specifically addresses adapters as erasure, so the adapter argument below is inference from general critiques, leakage studies and hash guidance.

### Cited Findings
**Regulators**
- EDPB Opinion 28/2024: a model's anonymity depends on whether data can be extracted from it or outputs relate to data subjects (para. 38), and likelihood must be "insignificant" (para. 43); read via a law-firm summary — [Gibson Dunn](https://www.gibsondunn.com/unboxing-the-edpb-opinion-on-ai-models/), [Opinion](https://www.edpb.europa.eu/system/files/2024-12/edpb_opinion_202428_ai-models_en.pdf)
- The same summary lists measures facilitating erasure as mitigations, and reads the Opinion as allowing erasure from model output data rather than the model. That is a law firm's interpretation — [Gibson Dunn](https://www.gibsondunn.com/unboxing-the-edpb-opinion-on-ai-models/)
- EDPB Guidelines 02/2025 on blockchain: a consultation response quotes them as saying "hashes of personal data will still be considered personal data", and a summary says unsalted hashes are generally insufficient for public chains. Second-hand, and a later final version is reported — [response](https://www.edpb.europa.eu/sites/default/files/webform/public_consultation_reply/comment-on-edpb-guidelines-02_2025-dennis-pasveer.pdf), [summary](https://ppc.land/edpb-forces-blockchain-firms-to-avoid-storing-personal-data-on-chain/)
- EU AI Act Article 53 coverage found concerns copyright policy, opt-outs and training summaries, with nothing found on unlearning or fact removal. Sources disagree on some dates and fines — [Clifford Chance](https://www.cliffordchance.com/insights/resources/blogs/ip-insights/2025/10/copyright-compliance-under-the-eu-ai-act-for-gpai-model-providers.html), [Jones Day](https://www.jonesday.com/en/insights/2025/08/eu-ai-act-european-commission-publishes-generalpurpose-ai-code-of-practice)

**Critics**
- Cooper et al.: "Output suppression is not a replacement for removal of observed information", and removal "does not guarantee meaningful output suppression", since a model may still produce a phone number whose training data was removed — [2412.06966](https://arxiv.org/html/2412.06966v1) [not cited]
- The same paper says that if law required proof data was never observed, methods "that fall short of a guaranteeing structural removal" would likely not suffice, and that adequacy depends on the legal domain — [2412.06966](https://arxiv.org/html/2412.06966v1)
- Survey view: verified forgetting asks for post-deletion tests bounding recovery by adversarial probes (search summary) — [2604.16548](https://arxiv.org/pdf/2604.16548) [not cited]
- Execution-state unlearning reports that deleting a plaintext record leaves leakage unchanged because derived state survives (search summary) — [2609.04875](https://arxiv.org/pdf/2609.04875) [not cited]
- Restored checkpoints are the largest resurrection channel at 92%, and the author suggests deletion APIs with receipts and a mapping to GDPR obligations — [Lu](https://neurips.cc/virtual/2026/176972)
- State-exact deletion stresses that it covers replay-store redaction only, not backups or caches, and claims no legal sufficiency — [2508.12220](https://arxiv.org/html/2508.12220)

**Adapter leakage, general**
- LoRA fine-tuning was found highly resistant to data extraction attacks — [Wang and Li, 2506.20856](https://arxiv.org/pdf/2506.20856) [not cited]
- Yet LoRA-Leak reports membership inference reaching 0.775 AUC under conservative settings, so sources disagree on how much LoRA protects — [2507.18302](https://arxiv.org/pdf/2507.18302) [not cited]
- These studies concern fine-tuning on datasets and not adapters that exist to emit one fact.

### Inferences
- **RELIC's position is better than weight unlearning on the structural test.** Deleting an adapter fits Cooper's "structural removal", since the base never saw the fact. That holds only for the store's own state.
- **The likely objections to "erasure" are:**
  1. The base may already know the fact. Return to base leaves that untouched, and the `δ=∅` branch shows such cases exist in the store.
  2. Copies: backups, saved store files, training logs and shard source text for retraining. Shard adapters require keeping facts to retrain, which is itself retained personal data.
  3. The log: it records the identifier and state hash (`main.tex:413`). A hash over active entries is not plainly a hash of one person's data, but the EDPB's hash statement means this needs an argument. Whether identifiers derive from content was not checked.
  4. Downstream outputs and generalisation, per Cooper.
  5. An active adapter would fail the anonymity test by design, as its purpose is to output the fact. So the store is personal data while the entry is live, and erasure applies to it directly.
- **Suggested wording:** "supports" or "is a technical precondition for" erasure of the stored entry, and no claim of compliance. 2508.12220 disclaims in the same way.
- `gdpr2016` is [cited]; adding the EDPB Opinion would anchor the compliance framing.

### Gaps
- **Primary text not read:** the EDPB Opinion PDF did not parse, so paragraph references are from Gibson Dunn. Search summaries also said the Opinion names post-training suppression techniques and allows erasure beyond Article 17(1) grounds, and that controllers should assess unlearning techniques; these could not be traced to a specific passage, so they are not asserted here.
- **Not found in this search:** any source on whether deleting an adapter or LoRA counts as erasure, any regulator text on per-fact removal, or any link from the EU AI Act to unlearning. The Code of Practice's copyright chapter text was not read directly.
- Final text of EDPB Guidelines 02/2025 was not confirmed, including its treatment of commitments and key destruction.
- A legal opinion would be needed for any real compliance statement; these notes are a literature reading only.
