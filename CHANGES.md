# Changes on branch fix/ledger-integrity

These changes make the library do what the paper describes while keeping every frozen record up to
entry 159 untouched and reproducible (every behavior change has a switch, and the runners of entries
up to 159 set it). Follow-up GPU campaigns (entries 160 to 168) were subsequently run on an RTX 5060
Laptop GPU and recorded separately under `results/live_learning/confirm/`.

## 1. One system prompt for training, anchor, divergence and serving

Before: training pairs had no system message (Qwen's template then inserts its default one), the
KL anchor and the divergence D used for kappa ran under "Kısa ve net cevap ver.", and serving
used "Answer briefly.".

Now: `DeltaStore.train_system`, `anchor_system` and `system` are class attributes, all
`serving.SYSTEM` ("Answer briefly.") by default. `_pair_step`, `_logits`, `embed`, `answer` and
`answer_routed` read them; `base_answer` and `serve_expert` read the store's `system`.
`hyper_spike.py` reads the anchor and training prompts from the store.

Switch: `use_prompts(store, LEGACY_PROMPTS)`. Every runner in `confirm/` that builds a
`DeltaStore` calls it right after construction (a test checks this). The slice-1 store in
`text/ledger.py` pins its own prompts, which also keeps `answer()` under the Turkish instruction
those records used. `rank2_confirm.store_logits` and `soft_prompt.py` keep their hardcoded
anchor prompt, which is the legacy one.

Changed default: `DeltaStore.answer()` with no `system` now uses `store.system`; it used the
Turkish instruction.

## 2. Adapters stored at the size the paper states

Before: 373 KB was computed (`adapter_size.stored_bytes`); `Ledger.save` wrote fp32 tensors
padded to rank 16 (about 8.7 MB per fact), and notless_eval's parts rank-2 fp32 (about 1.1 MB).

Now (`relic/adapters.py`): `quantize_rows` / `dequantize`, with `_int8_rows` defined as their
composition; `pack_delta` / `unpack_delta` / `packed_nbytes`; `train_adapter_packed`, which
packs the trained adapter directly; `train_adapter` is `pad(unpack_delta(train_adapter_packed))`
and gives the same values as before. `narrow` moved here from notless_eval; `trim_rank` drops
only zero padding. `pack_delta` never loses information: a delta goes into int8 only if an exact
int8 representation of every row exists (`exact_rows`, which also handles rows whose fp16 scale
is subnormal and does not requantize to itself), otherwise it stays fp32.

The ledger keeps `packed[fid]` beside the padded `store.deltas[fid]`. `Ledger.save` writes only
the records, each as one byte buffer with an index; `load` rebuilds the padded adapters. For the
Qwen2.5-1.5B shapes a record is 372,960 bytes; the file grows by about 388 KB per entry, the
rest being the index of module names and the entry's text.

Numerical note: the old `_int8_rows` returned -0.0 where a negative value rounds to zero; the
new one returns 0.0. The values are equal; only the sign bit of zeros differs.

## 3. Replacing a fact can be undone

Before: an update dropped the entry it replaced; revoking the update left the slot empty.

Now: `history[fid]` holds the entries an entry superseded. `revoke(fid)` of an active entry
removes it and brings back the last entry it superseded; `revoke(fid)` of a superseded id erases
that snapshot, delta included. The log records `restored` and, for an erasure, `purged_from`.

Switch: `Ledger(..., keep_history=False)` restores the old behavior. Set in `slot_eval.py`
(E103, E122), `slot_fresh.py` (E115), `ledger_smoke.py` (E121, E144), `ledger_parity.py` (E144)
and `notless_eval.py --system legacy` (E146, the default).

## 4. One write can be removed without the others

Before: a same-answer write added a phrasing but had no record of its own; revoking its id
raised KeyError.

Now: `writes[fid]` lists the writes of an entry, its own first, with `added_phrasing`.
`revoke(entry)` still removes the fact with all its writes (E122). New `retract(write_id)`:
a duplicate is dropped, and its phrasing with it unless another write has the same prompt (the
flag passes to that write); the entry's own write is replaced by the next write, which is written
again (trained when the ledger has a model, committed without an adapter otherwise); the last
write is a revoke. Tests check each case against a ledger in which the write never happened.
Ids are unique across entries, writes and history; a reuse raises ValueError and changes
nothing. Removing a duplicate write's id with `revoke` raises KeyError and names `retract`.

Changed behavior: committing an id that is already used, even for the same fact, now raises.

## 5. State hash v2

`h0` now also covers kappa (`Ledger.kappa`, which `write()` uses; `write()` no longer takes a
kappa argument), `keep_history`, LADDER, the R2 spec, the LoRA+ factor, steps, learning rate, the
three prompts, a digest of the 40 held-out canaries and of the anchor prompts, and the model
revision (`DeltaStore.revision`, read from `model.config._commit_hash`; `base_hash` includes
it). Each entry adds its whole fact, its writes (sorted by id) and its history; delta digests are
computed from the stored record. Files are `"format": 2`. A file without a format is checked with
the old hash (`_legacy_state_hash`, using `DeltaStore.legacy_base_hash`) and then converted, with
an empty history and one write per entry, since format 1 kept neither. A test loads a file
written by the code before this branch (`tests/data/ledger_v1.ledger`).

## 6. The log records what the paper says it records

`commit(fact, delta=None, **extra)` passes `extra` into the log record. `write()` logs the rung,
its D, the D of every rung tried, the seed and the seconds of the whole write. A rejection is
logged as `{"action": "reject", "entry", "tried", "seconds"}` with the unchanged state hash, and
`write()` returns that record (it returned `"rejected"` without logging). notless_eval takes the
seconds from these records instead of timing on its own, and maps `reject` to `rejected` in its
own events so its output schema is unchanged.

## 7. Removal timing includes the router rebuild

`revoke` and `retract` rebuild the router inside the lock and log their `seconds`. notless_eval
reads the removal time from the log.

## 8. Kappa from the adapters the store writes

New `confirm/kappa_calib.py` (draft entry 160): 300 first-rung rank-2 adapters on the
development split (checked disjoint from every earlier draw) give kappa as the p99 of D with a
bootstrap interval; 50 harmful adapters go through every rung of the ladder, and the share
stored is read under the new kappa and under 0.968. `--smoke`. Not run.

## 9. The fresh set through the library write path

`notless_eval.py` takes `--facts {main,fresh}` (fresh is the E137 draw), `--system
{legacy,current}`, `--kappa` and `--prereg`; anything other than the E146 run needs `--prereg`
and writes to its own files. Its summary adds the counts of insert, duplicate, update and reject,
the median and interquartile range of seconds per write, the median seconds per removal, and
the removed facts with a history. Under the current system a fact is removed by its own id. The
wrong-route reading counts and reports the questions it skips. Current-system runs save their
ledger for entry 163. `--report --variant` combines the two datasets of any run.

## 10. Time to first token

New `confirm/ttft_eval.py` (draft entry 163): routing, adapter swap, prefill and first token
against the base model alone, on routed and never-routed queries, with synchronize, warmup and
repeats; median and interquartile range per part. `--smoke`. Not run.

## 11. Pre-registration drafts

Entries 160 to 165 in `docs/LIVING_MODEL_CONFIRMATORY_PREREG.md`, marked as drafts, with
every prediction as TODO(author). None is pinned or tagged.

## Fixes before any GPU run

12. The state file records the ledger's settings (tau, slot_theta, duplicate_theta,
    relation_tau, kappa, keep_history) and the store's prompts. `Ledger.from_file(path, store,
    scorer)` rebuilds the ledger with them and checks the hash; ttft_eval loads with it. Before,
    a ledger saved with RELATION_TAU could only be loaded by a caller that knew it.
13. notless_eval `--system current` builds its Ledger with RELATION_TAU, so removal, pronoun,
    wrong-route and MMLU/ARC readings route as the leak readings do. One global threshold is
    read only as the named comparison `route_global`, served where it routes differently.
14. `quantize_rows` raises on a non-finite value (a NaN row used to become zeros).
    `Ledger.write` rejects such a rung before its divergence and logs it in
    `rejected_rungs`; `commit` refuses such an adapter.
15. Every phrasing has an owner, the write that introduced it, carried across updates.
    Erasing a superseded entry or retracting a write removes the phrasings it gave from every
    record, the active entry included; `retract` also works on a write inside the history.
    Owners are in the state hash. Format-1 files get each phrasing owned by its entry.
16. `retract` is atomic: a failure halfway restores the ledger, log included. Rejected
    replays are listed in `rejected_replays`, and `rebuilt_from` names the write stored.
17. kappa_calib reads harm for every adapter (retention on 100 zsRE development questions
    with the adapter forced, share of changed canaries) and reports the AUROC of D for harm
    above thresholds the entry sets.
18. notless_eval reads every entry a removal restored and counts its facts in retention.
19. ttft_eval times the swap back to the full set on its own, outside the time to first
    token. `DeltaStore` warns when the model revision is unknown.

## Router vNext and pre-run runner fixes

20. New `relic/router_index.py`: incremental $O(|q|)$ `SubjectIndex` with Turkish `İ`/`ı`/`I`
    1-to-1 folding (`normalize_v2`), deterministic final-token Turkish inflectional suffix
    stripping (`TURKISH_SUFFIXES`), and SymSpell prefix-delete fuzzy matching (`prefix_len=7`).
21. New `relic/verifier.py`: frozen multilingual Stage-2 `FactVerifier` protocol and
    implementations (`RerankerVerifier` for `BAAI/bge-reranker-v2-m3`, `NliVerifier` for
    `MoritzLaurer/mDeBERTa-v3-base-mnli-xnli` with plural-safe hypothesis) plus `LangSplitScorer`.
22. `TwoStageRouter` in `relic/router.py` and `Ledger(..., router_mode="vnext", verifier=...)`
    with `format: 3` / `state-hash-v3` (hashing verifier config, revision, router options, and
    per-entry write-time `rewrites`). `router_mode="legacy"` remains the default and keeps
    `format: 2` / `state-hash-v2` unchanged.
23. New `confirm/router_vnext_eval.py` (draft entry 164): routing-only study comparing `relenc`,
    `lang_split`, `vnext_bge`, and `vnext_mdeberta` on CounterFact, zsRE, MMLU/ARC, BMIKE-53
    (Columns A and B), E142 labelled items, E137 fresh natural questions, cached-rewrite ablation,
    synthetic hub slice, and GPU/CPU latency. Run and decide promotion before entries 161 to 163.
24. `kappa_calib.py` catches `NonFiniteAdapter` on benign and harmful rungs, counts non-finite
    adapters in the report, and skips the gate as entry 160 specifies. `ttft_eval.py` brackets
    routing with `torch.cuda.synchronize()` and supports format-3 `vnext` ledgers (`--verifier`,
    `--shortlist-scorer`).
25. `QwenRerankerVerifier` (`Qwen/Qwen3-Reranker-0.6B`, instruction-aware yes/no logit scoring)
    added to `relic/verifier.py` (`VERIFIERS["qwen3_reranker"]`) and wired as the fifth arm
    `vnext_qwen3` in `confirm/router_vnext_eval.py` (draft entry 164).
26. `SubjectIndex` (`relic/router_index.py`) now reverses Turkish final-consonant softening on
    vowel-initial suffixes (`ğ -> k` for stem len >= 4, `b/c/d -> p/ç/t` for stem len >= 5) and
    matches 2-3 char all-uppercase aliases (`IBM`, `USA`, `MIT`) case-sensitively when
    `short_acronyms=True` (default matching `morphology`, preserving `morphology=False` parity).
27. `resolve_reference_independent` (`relic/router.py`) and `Ledger(..., store_independent_coref=True)`
    provide store-independent English/Turkish pronoun resolution that abstains on ambiguous
    multi-entity turns, restoring Proposition 2 locality on multi-turn queries.
28. Fast write-path engineering (`relic/ledger.py`, `relic/adapters.py`): in-place PEFT training
    on `store.model` via temporary `"__train__"` adapter (eliminating 3 GB base-model reloads and
    CPU roundtrips per rung), cached base canary logits (`_cached_base_logits`), batched
    `_logits_batch` and `_batch_step`, and zero-state tracking in `materialize()`.
29. New `relic/adapter_vnext.py` and `confirm/adapter_vnext_pilot.py` (draft entry 165):
    localized MLP `down_proj` bands (96-144 KB at r=2, 48-72 KB at r=1), KLOD bounded loss
    (`klod_loss`), same-subject negative-relation KL anchoring (`select_subject_negatives`),
    static diagonal Fisher penalty (`estimate_diagonal_fisher`, `fisher_penalty`), ALOE-style
    ~3 KB dead-zone `ActivationGate`, diversified EN/TR rewrite prompt, `ConformalKappa`, and
    `ADAPTIVE_LADDER` (`r=1 -> r=2`).
30. Deep reliability, security, and performance hardening across `relic/` and `notless_eval.py`:
    log-space NaN-safe `_forward_kl`; `try...finally` + `disable_adapter()` protection in
    serving/store/rewrites; `weights_only=True` default in `Ledger.from_file`/`load`;
    batch- and padding-safe `ActivationGate` hooks; bounded LRU caches cleared on
    `revoke`/`retract`; lazy `_PackedDeltaMap` (~23x lower RAM) with narrow-slice `materialize()`
    and same-adapter skip; pre-tokenized training loops + `Ledger(..., batched_train=...)`;
    `exact_rows` row-0 pre-check; `SubjectIndex` span ranking, case-sensitive short subjects,
    and precomputed relation keys; non-glibc `trim()` guard; device-preserving fallback;
    vnext/rewrite mismatch guard; and `notless_eval.py` removal/word_hit/token-limit fixes.
31. Cross-process file locking (`fcntl.flock` on `Ledger.save`/`from_file`), model-agnostic
    relative depth targeting (`depth_down_proj_spec`, `num_transformer_layers`), configurable
    `klod_alpha` (default `0.99` when `adapter_mode="vnext_klod"`), `make_scorer("lang_split")`
    and `relenc-m` in `relic/router.py`, and `--facts fresh170` in `notless_eval.py` for the
    tagged SS167 confirmatory run (`prereg-ss167`, entries 167 and 168).
32. Uncalibrated-combination guard in `Ledger.__init__` (emits a `UserWarning` when
    `adapter_mode="legacy"` is paired with unified prompts, per E160); `target_loss` variants
    (`"hinge"`, `"ce"`, `"hinge_first_ce_tail"`) in `klod_loss`/`train_adapter_vnext`;
    store-independent `write_self_check` (`A1_S28` retry on own probe miss, gated by `kappa`);
    independent `conditional_retention`, `exact_text_identity`, and single/multi-token edit
    reporting in `notless_eval.py` (`--facts fresh175`, tagged `prereg-ss169`, entries 169–170).
33. Entry 172 (author's decision, E143 precedent): promoted the calibrated unified-prompt
    configuration (`adapter_mode="vnext_klod"`, `klod_alpha=0.99`,
    `klod_target_loss="hinge_first_ce_tail"`, `write_self_check=True`, `KAPPA_VNEXT=1.0293`,
    and `DEFAULT_SCORER="lang_split"` + `Ledger.default(...)`) to library default so the
    write-time divergence check measures the served prompt validly, at an explicit paired cost
    of `-0.085 [-0.120, -0.050]` on CounterFact paraphrases (entry 171). `LEGACY_PROMPTS`,
    `KAPPA=0.968`, and `adapter_mode="legacy"` remain intact for E1–E159 reproduction (explicitly
    passed by `ledger_parity.py`, `ledger_smoke.py`, `slot_eval.py`, `slot_fresh.py`, and
    `notless_eval.py --system legacy`), and the E160 warning on `legacy + unified` remains active.

## Reproducing old entries

- Entries up to 159 in `confirm/`: run the runner as it is; it sets `LEGACY_PROMPTS`, and the
  Ledger runners set `keep_history=False`.
- E146: `notless_eval.py --dataset ... ` with the default `--system legacy`.
- Slice-1 records: `text/ledger.py`'s store keeps their prompts.

## Readings to rerun under the current system

- Router vNext routing-only promotion check (before E161 to E163): entry 164.
- Kappa of E69: entry 160.
- The fresh-set readings of E137 and E139: entry 161.
- E146, and the unfinished zsRE half of entry 145: entry 162.
- Time to first token, never measured: entry 163.
- Readings that train or serve adapters (wrong route E114, capability E116, aliases E119 and
  E121) describe the old prompts; they need a rerun before the paper reports them for the
  current system. Routing-only readings (E76, E109, E139's routing, E156, E159) do not use the
  language model's prompts and are unaffected.
