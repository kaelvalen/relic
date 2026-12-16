# live-learning sandbox: state checkpoint

## Pinned confirmatory study SS169 / E170 & mechanism ablation (2026-12-15, `prereg-ss169`)

1. **Post-hoc saved-ledger retention replay (`posthoc_retention_check.json`):** across `E161 zsRE`, `E168 CF`, and `E168 zsRE` (300 unremoved facts each), `conditional_retention = 1.000` (`283/283`, `300/300`, `289/289`), `route_identical = 1.000`, `adapter_digest_identical = 1.000`, `exact_text_identity = 1.000` (`0` mismatches).
2. **NT-KL mechanism & `alpha > 0.99` ablation (`ntkl_ablation_eval.json`, `n=100` CF + `100` zsRE):**
   - `ce_ntkl_nohinge` (no hinge): CF para `0.73` (`-0.17` vs `klod_a99 0.90`), zsRE para `0.79` (`-0.10`) -> proves KLOD's linear logit-odds hinge is mechanistically essential alongside NT-KL/prefix-KL.
   - `alpha=0.995` / `0.999` lose wrong-route (`0.845 -> 0.828 -> 0.824`) and raise E3 (`0.66 -> 0.77`) -> confirms `alpha=0.99` peak.
   - `hinge99_cetail` lifted zsRE dev multi-token edit to `0.97` (`0.9674`), and `write_self_check` (`A1_S28` retry) recovered `4/5` remaining hard multi-token misses at `D=0.007..0.047`.
3. **`n=300` pooled `kappa` calibration (`kappa_out_of_recipe_n300_cetail.json`):** `kappa = p99 = 1.0293` (`[0.8526, 1.2033]`, `D_med=0.0459`, wr ret `0.890`); coarse harm `75/75` rejected (`AUROC 1.000` canaries `>0.50`, `0.968` ret drop `>0.40`); mild harm (`>0.15`) AUROC `0.838` with `120/121` benign mild-harm adapters passing `kappa`.
4. **Pinned `fresh175` confirmation (`prereg-ss169`, `notless_eval_fresh175_current_klod_a99_cetail.json`, 58m39s, 800 unseen facts `seed=175`):**
   - **7/8 independent criteria held:** zsRE edit **`0.9925`** (`1.000` single-tok, `0.9919` on 370 multi-tok), zsRE para **`0.930`**, unconditional retention `0.990`, **`conditional_retention 1.000` & `exact_text_identity 1.000`** on BOTH datasets, CF edit `1.000`, E3 `0.0275`, wrong-route `0.797` (`+0.427` vs `both_r2`, `+0.129` vs `adapter_r2`), MMLU/ARC `0/1000` routed & `+0.001` forced diff.
   - **1/8 narrow miss:** CF routed paraphrase `0.7825` (`-0.0175` vs `0.80`; `0.7925` pooled across 800 unseen CF facts in E168+E170; reflects `~0.11` dev-to-fresh winner's curse). `A1_S28` self-check triggered on `2/400` CF (`2/2` edit & para) and `22/400` zsRE (`19/22` edit, `21/22` unseen para). Per pinned rule, `adapter_mode="legacy"` stays default with an explicit E160 `UserWarning` under unified prompts.
5. **E171 paired descriptive reading (`notless_eval_cf_fresh175.json`, `paired_fresh175_klod_vs_legacy.json`, 1h35m):** exact E146 legacy (`28L q/v`, `LEGACY_PROMPTS`, 373 KB) on the same 400 `fresh175` CF facts gave edit `0.9975`, paraphrase `0.8675`, wrong-route (24 tok) `0.578`, median write `9.71 s`, exact text identity `1.000`. Paired `E170 KLOD - E146 legacy`: paraphrase **`-0.085 [-0.120, -0.050]`** (`303` both, `44` legacy-only, `10` KLOD-only, `43` both-miss), wrong-route **`+0.219 [+0.184, +0.254]`**, MMLU forced `0.000 [-0.015, +0.014]`, `2.58x` smaller, `5.2x` faster.
6. **E172 author's decision (E143 precedent):** promoted `vnext_klod` (`L20_25 down_proj`, 144 KB, `alpha=0.99`, `hinge_first_ce_tail`, `write_self_check=True`, `kappa=1.0293`) + `lang_split` to default in code, `system.csv`, and paper `tab:config`. Primary rationale: write-time divergence check validity (legacy `kappa=0.968` was measured under an unserved Turkish prompt — a design defect; unified legacy `q/v` fails E160 with `D_med=1.30`, `kappa=3.75`). Wrong-route gain (`+0.219`, expected per-query `~0.007` at observed rates) is secondary/conditional; `-0.085` CF paraphrase loss is accepted and logged as open work (`synrw` syntactic rewrites planned with winner's-curse-adjusted forecast). Legacy remains preserved for E1–E159 reproduction with the E160 warning active under unified prompts.

## Pinned confirmatory study SS167 / E168 & diagnostics (2026-12-15, `prereg-ss167`)

1. **8-arm factorial + `alpha` scan + unified-prompt note (`factorial_alpha_note_eval.json`, `n=100` CF dev, 1000 wr/arm):**
   - `legacy_prompt_qv_ce` para `0.95` / wr `0.581` / `D_med 0.462` -> `unified_qv_ce` para `0.91` / wr `0.487` / `D_med 1.398` (prompt unification alone costs `-0.04` para, `-0.094` wr, and `3x` higher `D`).
   - `L20_25 down_proj` KLOD `alpha` scan: `k85` para `0.79` (wr `0.878`) -> `k95` `0.86` (wr `0.866`) -> **`k99` `0.90 [0.84, 0.95]`** (edit `1.00`, wr `0.845`, `D_med 0.0815`, 144 KB, `1.18 s`), beating `unified_L20_25_ce` (`0.86` / `0.704`) and dominating `unified_note_only` (edit `0.83`, para `0.70 [0.61, 0.79]`, wr `0.530`) on every axis.
2. **Out-of-recipe harmful `kappa` validation (`kappa_out_of_recipe_eval.json`, `n=150` benign + `3x25=75` canary-disjoint harmful, `alpha=0.99`):**
   - Benign `D_med 0.0561`, **`kappa = p99 = 1.1075` (`[0.8373, 1.3132]`)**, wr ret `0.880`.
   - Rejection at `kappa=1.1075`: `harmful_ce_no_kl` **`25/25`** (`D_med 10.71`, ret `0.14`), `harmful_canary_poison` **`25/25`** (`D_med 16.06`, ret `0.26`), `harmful_high_norm` **`25/25`** (`D_med 2.70`, ret `0.30`). Pooled AUROC (`n=225`): **`0.9501`** (`ret_drop > 0.25`, `104/121`), **`0.9719`** (`ret_drop > 0.40`, `81/144`), **`0.9937`** (`canaries_changed > 0.50`, `79/146`).
3. **Pinned `fresh170` confirmation (`prereg-ss167`, `notless_eval_fresh170_current_klod_a99.json`, 58m09s, 400 CF + 400 zsRE strictly unseen `seed=170`, `KLOD(alpha=0.99)`, `kappa=1.1075`, `lang_split`):**
   - **6/8 pinned criteria held:** CF edit `1.000`, CF para **`0.8025`** (`>= 0.80` held), CF E3 `0.040`, CF removal `return 1.000` / `retention 1.000`, wrong-route **`0.801`** at 24 tok (`+0.431` vs `both_r2`, `+0.133` vs `adapter_r2`), MMLU/ARC **`0/1000`** routed & forced `-0.004`, zsRE `loc 0/400`, zsRE `return 1.000`, zsRE para `0.905`.
   - **2/8 pinned criteria missed narrowly:** zsRE edit **`0.9625`** (`< 0.98`) and zsRE removal retention **`0.9633`** (`< 0.98`). 13/15 misses are single-digit date/year off-by-one errors on multi-token dates under 16-step KLOD. Per SS167's pinned rule, `adapter_mode="legacy"` remains the library default; `vnext_klod (alpha=0.99, kappa=1.1075)` and `make_scorer("lang_split")` remain available opt-ins.

## Completed campaign (2026-12-15, branch `fix/ledger-integrity`, RTX 5060 8 GB)

All queued studies (E164, E164 Phase-2, E165, E160, E160b, E161, E162, E163) have been executed
and saved under `results/live_learning/confirm/`. E1 to E159 frozen evidence is unchanged.

1. **E164 (`router_vnext_eval.json`, 30m34s, 5 arms, N=1000 CF/zsRE, N=1031 BMIKE-53, E142/E137):**
   - `relenc` & `lang_split`: CF para `0.903`, zsRE para `0.745`, CF E3 `0.040`, MMLU `0/1000`,
     E142 AUROC `0.685`, E137 near `0.201`, GPU `3.96 / 3.99 ms`. `lang_split` lifts BMIKE Col-A TR
     AUROC `0.532 -> 0.936` (`lang_split_oracle 0.939`) with zero English loss.
   - Zero-shot `vnext_*`: strong cross-lingual/question gains (`vnext_bge` Col-A TR AUROC `0.963`,
     Col-B TR `0.644`, EN question `0.695`, GPU `6.42 ms`; `vnext_qwen3` EN question `0.727`,
     E142 gap `0.429`, GPU `17.02 ms`; `vnext_mdeberta` E142 AUROC `0.732`, E137 near `0.141`)
     but failed CF cloze paraphrase (`0.422-0.557` vs `0.903`) -> `winner: null`.
2. **E164 Phase-2 (`train_bge_verifier.py` -> `router_vnext_eval_bge_ft.json`, 11m16s):**
   - Offline LoRA (`r=8`, 1 epoch, 24k subject- & relation-disjoint SS76 pairs, 94.5 s) lifted
     `vnext_bge` to `CF_probe 1.000`, `zsRE_para 0.777` (+3.2 pts over `relenc`), `BMIKE Col-A TR
     AUROC 0.966`, `Col-B TR 0.957`, `E142 0.684`, but template-only negatives collapsed `tau` to
     `0.0075` (MMLU `39/1000`, E137 near `0.819`). Default router stays `relenc + RELATION_TAU`.
3. **E165 (`adapter_vnext_pilot.json`, 53m44s, n=50 dev CF facts, 1000 wrong-route pairs/arm, `--band=L20_25`):**
   - `baseline_qv_r2` (28-layer `q/v`, 373 KB): edit `1.00`, para `0.82`, wrong-route `0.614`,
     `D_med 1.229`, `>kappa 52%`, `2.15 s`.
   - **`down_proj_klod` (`L20_25`, 6 layers `down_proj`, KLOD, 144 KB):** edit `1.00`, para `0.80`,
     forced E3 `0.56`, wrong-route **`0.871` (+25.7 pts)**, `D_med` **`0.061` (20.3x lower)**,
     `>kappa` **`0%`**, **`144 KB` (2.58x smaller)**, **`1.75 s`**.
   - `down_proj_adaptive_r1_r2`: `81 KB` (4.6x smaller), edit `1.00`, para `0.70`, wrong-route `0.900`,
     `D_med 0.037`. `down_proj_klod_contrast`: forced E3 `0.36` (-22 pts). `down_proj_klod_gated`:
     `D_med 0.0001`.
4. **E160 vs E160b (`kappa_calib.json` 2h50m vs `kappa_calib_vnext_klod.json` 1h20m, 300 benign + 50 harmful x 7 rungs):**
   - E160 (`legacy q/v` under unified `"Answer briefly."`): benign `D_med 1.3019`, `p95 2.9031`,
     `kappa_p99 3.7528` (`[3.40, 4.18]`), benign retention `0.500`, canaries changed `0.775`;
     accepts `100%` of harmful adapters under `3.7528` (`84%` under `0.968`) -> fails E160 rule (i).
   - **E160b (`adapter_mode=vnext_klod`, `L20_25 down_proj` + KLOD, 144 KB):** benign `D_med 0.0404`
     (**32.2x lower**), `p95 0.3898`, **`kappa_p99 0.7333` (`[0.579, 0.881]`)**, benign retention
     **`0.920` (+42 pts)**, canaries changed **`0.275` (-50 pts)**. Even under `lr=1e-3, 32 steps`,
     KLOD's bounded logit-odds hinge prevented over-editing (`ret_med 0.870`, `0/650` adapters with
     >50% canary change vs `643/650` in E160; AUROC `0.8815` for >50% retention drop).
5. **E161 (`notless_eval_fresh_current_klod.json`, 1h03m, 800 fresh facts, `vnext_klod`, `kappa=0.7333`):**
   - CF fresh (400): edit `0.995`, para `0.7525`, pronoun `0.995`, E3 `0.0425`, E2 `0.005`, `0` rejected
     (`393/400` rung `A1`, `1.94 s`), removal `return 1.000` / `retention 1.000` (`5.7 ms`), wrong-route
     `0.841` (`0.835` at 24 tok, `+0.465` vs `both_r2`), MMLU `0/1000` routed, forced `0.666` vs base `0.665`.
   - zsRE fresh (400): edit `0.9375`, para `0.865`, pronoun `0.9375`, `loc 0.000`, `400/400` rung `A1`
     (`2.23 s`), removal `return 1.000` / `retention 0.9433` (`6.5 ms`).
6. **E162 (`notless_eval_current_klod.json`, 2h26m, 2000 main facts, `vnext_klod`, `kappa=0.7333` — ALL 6/6 RULES PASS):**
   - CF main (1000): edit **`0.998`** (vs `both_r2 0.995`), para `0.693`, pronoun `0.998`, E3 `0.037`,
     E2 `0.005`, `natural_uniform 0.000`, distractor `0.000`, `0` rejected (`965/999` rung `A1`, `1.94 s`),
     removal `gone 1.000` / `return 1.000` / `retention 0.9989` (`35.9 ms`), wrong-route **`0.849`**
     (`0.845` at 24 tok, **`+0.475`** vs `both_r2 0.370`, **`+0.177`** vs `adapter_r2 0.668`),
     MMLU **`0/1000`** routed, forced **`0.665` vs base `0.665` (`+0.000`)**.
   - zsRE main (1000): edit **`0.989`** (vs `both_r2 0.986`), para **`0.961`** (no note!), pronoun `0.989`,
     distractor `0.000`, `loc 0.000`, `0` rejected (`794/794` rung `A1`, `2.09 s`), removal `return 1.000` /
     `retention 0.9896` (`30.7 ms`).
   - Saved ledger: `results/live_learning/confirm/notless_ledger_cf_current_klod.ledger` (998 entries, 144 KB/fact).
7. **E163 (`ttft_eval_klod.json`, RTX 5060, 100 routed + 100 MMLU/ARC x 5 repeats):**
   - `routed_share = 1.000`, `never_routed_that_routed = 0`.
   - Routed TTFT: base **`12.72 ms`** vs store **`14.76 ms`** (**`+2.04 ms` overhead**: `0.35 ms` route +
     `1.48 ms` 144-KB swap + `12.88 ms` first token; `0.56 ms` swap-back).
   - Never-routed TTFT: base **`18.99 ms`** vs store **`20.24 ms`** (`0.59 ms` route, `0.004 ms` swap).

## Current state (2026-12-14, branch `fix/ledger-integrity`)

- **Frozen evidence:** entries 1 to 159 in `docs/LIVING_MODEL_CONFIRMATORY_PREREG.md`, tabulated in
  `paper/findings/` and compiled into `paper/main.tex`. No GPU job has run on this branch and no
  recorded result has changed.
- **Library changes on `fix/ledger-integrity`** (full list in `CHANGES.md`):
  - Unified system prompt (`"Answer briefly."`) across training, KL anchor, divergence, and serving,
    with `use_prompts(store, LEGACY_PROMPTS)` pinning E1 to E159 reproducibility.
  - True int8-rows packed persistence (~373 KB per rank-2 adapter), reversible updates (`history`),
    per-write `retract(write_id)` with phrasing ownership and atomic rollback, non-finite adapter
    guards, `state-hash-v2` (including `DeltaStore.revision`), and `Ledger.from_file`.
  - **Router vNext** (`docs/superpowers/specs/2026-12-04-router-vnext-design.md`): incremental
    $O(|q|)$ morphology-aware `SubjectIndex` (`relic/router_index.py`), frozen multilingual
    cross-encoder `FactVerifier` (`relic/verifier.py`), `TwoStageRouter` (`relic/router.py`), and
    `Ledger(router_mode="vnext")` with `format: 3` / `state-hash-v3`. Default remains
    `router_mode="legacy"` until E164 passes its decision rule.
- **Draft pre-registration entries (not pinned, not tagged, not run):**
  1. **E164** (`confirm/router_vnext_eval.py --prereg SS164`): routing-only promotion study for
     Router vNext (`relenc`, `lang_split`, `vnext_bge`, `vnext_mdeberta`, `vnext_qwen3`). Datasets
     (`raw/bmike_counterfact_tr.json`, `generated_keys.json`, `fresh_ladder_questions.json`,
     `general_eval.json`, `relation_encoder_mpnet`, `relation_encoder_mmpnet`) are present on disk;
     `BAAI/bge-reranker-v2-m3`, `MoritzLaurer/mDeBERTa-v3-base-mnli-xnli`, and
     `Qwen/Qwen3-Reranker-0.6B` are not yet in `~/.cache/huggingface/hub/` and will download on
     first run.
  2. **E165** (`confirm/adapter_vnext_pilot.py --prereg SS165`): dev-only pilot comparing
     localized MLP `down_proj` bands, KLOD bounded loss, same-subject negative-relation KL +
     diversified EN/TR rewrites, dead-zone `ActivationGate`, and adaptive `r=1 -> r=2` rank
     promotion against the 28-layer `q_proj/v_proj` baseline.
  3. **E160** (`confirm/kappa_calib.py --prereg SS160`): recalibrate `kappa` on 300 benign and 50
     harmful rank-2 adapters under the unified prompts.
  4. **E161** (`confirm/notless_eval.py --dataset {counterfact,zsre} --facts fresh --system current --kappa <E160> --prereg SS161`):
     800 fresh facts through `Ledger.write`.
  5. **E162** (`confirm/notless_eval.py --dataset {counterfact,zsre} --facts main --system current --kappa <E160> --prereg SS162`):
     1000 CounterFact and 1000 zsRE facts rebuilt under the current system (saves
     `notless_ledger_cf_current.ledger`).
  6. **E163** (`confirm/ttft_eval.py --ledger results/live_learning/confirm/notless_ledger_cf_current.ledger --prereg SS163`):
     time to first token through the ledger (supports `--verifier` if E164 promotes vNext).
- **Before launching GPU runs:** author fills `TODO(author)` predictions/margins in E160 to E164,
  commits and tags each entry (`prereg-ss164`, `prereg-ss160`, ...), checks `nvidia-smi` (shared
  8 GB RTX 5060), and queues jobs in `results/live_learning/confirm/gpu_queue.txt` via
  `results/live_learning/confirm/gpu_queue.sh`.

## Earlier state (2026-11-14)

The record runs to entry 159 of `docs/LIVING_MODEL_CONFIRMATORY_PREREG.md`; the next free entry is 160. The `prereg-*`
tags are pushed. The current findings are tabulated in `paper/findings/`. The main
evaluation of the default store (entry 145, `confirm/notless_eval.py`) has its CounterFact half; the zsRE half stopped
at 550 of 1000 writes and resumes from `results/live_learning/confirm/notless_parts_zsre/` when its queue line runs. The store with no note is the default by the author's
decision (entry 143), after failing its rule on CounterFact paraphrases (entry 137), and `Ledger` reproduces it (entry
144). Per-relation thresholds are `relation_tau` on `Ledger`. Entry 157 fixes the metric names (edit accuracy, not
efficacy). Closed since: an NLI signal for near-relation leaks (148), the hypernetwork (152), a null-space projection
(155), and two multilingual relation encoders (156, 159). On 2026-11-14 the weights of closed lines were deleted from
`results/`; their JSON results stay, so rerunning those runners retrains from scratch. Open: the zsRE half of that
evaluation, near-relation leakage, this store beyond 1.5B, routing outside English (a language-split router is the
proposed next entry), time to first token, and the model revision in the state hash. Long jobs go through `results/live_learning/confirm/queue_runner.sh`. The GPU is shared, so check
`nvidia-smi` first and never stop another project's process.

Everything below is the earlier log, kept as written.

## Checkpoint of 2026-10-03, after the VLM line

Handoff after context compaction. Everything below was committed on `main`; nothing was
pushed. The program: `docs/LIVING_MODEL_POSITIONING.md` (claim, audit Appendix A,
measured guarantees Appendix B). Rule of the house: every run is pinned in
`docs/LIVING_MODEL_SLICE_PREREG.md` before it runs; failures are recorded, not
patched silently; results JSON lives in `results/live_learning/` (untracked).

## Where the slice stands (all measured, all committed)

- Ledger core (`ledger.py`): per-fact LoRA deltas from a frozen base, summed in id
  order; `state_hash` = pure function of the delta set; G2 bitwise identity on
  revoke; revoke < 0.1 s, add ~3-5 s/fact.
- Composition result: deltas summed 0/18; the same deltas routed 18/18.
- Router: TF-IDF inverted, LLM last-token inverted, **MiniLM multilingual separated**
  (own 0.742 vs other 0.569, tau 0.656; paraphrase routing 6/6; abstention 4/4).
- KL-anchored deltas: per-expert KLD 10.96 -> 0.93 at full recall.
- Organ invariants: revoke/add move 0 remaining routing decisions (SEUF/GRIP failure
  mode measured as absent).
- Controller v0 (rule): recurrence >= 2 -> promote; 6 experts vs 18, recall 6/6.
- G1 failure atomicity: training exception and bad input leave no trace.
- Stream-v2 c6 (discriminative "7310"): provenance 1.00.
- Paraphrase augmentation: held-out set B routing 6/6, recall 6/6.

## Controller v1 (done): serve-first repair bandit

Measured on the same stream (6 facts x3 queries, 12 x1), code in `ledger_bandit.py`,
all pins and readings in the prereg: rule 6 experts / 16-18; eps bandit 0 / 15-18;
UCB decide-before-serve 17 / 17-18; **repair (serve first, UCB on observed misses)
3 experts / 18-18** - it promotes exactly the deterministic memory failures (p3, w3,
c2). The decision point (after the serve) mattered more than the exploration rule.

## Cross-session hybrid (done): `ledger_session.py`

The event stream (update, unlearn, two sessions) on the hybrid: v2 experts {w3, c2}
(tau 0.65, current-note training, current-token evaluation), s2 17/17, update and
unlearn honoured, capability 3/4 (cap4 was a tau false-positive fixed by 0.65; cap3 is
base-bound). The update replaced p3's need for an expert (note rewrite); the retrain
path for a promoted-then-updated fact is still unexercised (same commit transaction).

## VLM mirror (feasibility + v3, done): `vlm_mirror*.py`, `vlm_keys.py`

Qwen3-VL-2B-Instruct runs on the shared 8 GB. v0: the base sees, does not know a
nonce; a 12-step LoRA delta teaches it; zeroing revokes exactly; unanchored deltas
damaged a canary at that seed. Harness bug found and fixed: zeroing both LoRA factors
before training is a dead gradient point (`reset_lora`: B zero, A kaiming); the restore
diff is then exactly 0 for every lambda. v2: two image-keyed facts, served 2/2, revoke
exact, but abstention failed (DINOv2 keys 0.985 similar). Key comparison: CLIP beats
DINOv2 CLS/mean and concat on margin; v3 with CLIP keys and tau 0.97 passes all seven
checks - route 2/2, served 2/2 ("Tira"/"Vok"), canary clean, distractor refusal (d1
0.964, d2 0.522, d3 0.806), revoke abstains, A unaffected. Flagged: exact-panel
regime; 0.006 margin on the colour-swap distractor.

## VLM store port (done): `vlm_ledger.py`

The transaction core runs on Qwen3-VL-2B: CLIP-keyed per-fact deltas, `state_hash` over
the active tensors, KLD-capped `propose_and_commit` (adds 0.098 / 0.191; the
adversarial text-only candidate at 23.928 is refused with the hash unchanged), bitwise
revoke identity (pre-B and empty), save/load durability (hash equal) and a reloaded
session serving both facts 2/2. All eight checks pass.

## VLM repair controller (done): `vlm_controller.py`

The v1.2 policy on the VLM: serve -> miss -> UCB repair, KLD-capped commits. Stream A
x3, B' x3, C/D x1: all seven checks pass - base misses the first probes, experts 4
(KLDs 0.098/0.191/0.167/0.020), final readout 4/4 through the CLIP router, route
choices correct (max off-key sim 0.938 < tau 0.97), canary clean, hash changed. The
first miss defers twice (A repairs at q3); later facts promote greedily.

## VLM update/unlearn (done): `vlm_update_unlearn.py`

All nine checks pass: the update (revoke + retrain "Bora") commits (KLD 0.065) and
serves the new code with "Tira" gone; B' stays isolated; unlearn is silent; the hash
after unlearn equals the post-update hash bitwise (h4 == h2); canary clean; all commits
under the cap (~6 s per training).

## VLM scene variants (done): `vlm_variants.py`

All six checks pass: jittered / scaled / background-shifted variants of P1 route to the
P1 expert and serve "Tira"; cross-scene P2 abstains; tau_v 0.9425 by the pinned rule
(margin 0.0055, flagged). Caveat: the variant answers are indistinguishable from the
known text leak inside an expert - routing is the load-bearing mechanism; a visual
generalisation claim needs contrast-pair training.

## VLM contrast-pair expert (done): `vlm_contrast.py`

All nine checks pass: with negative scenes in training (P2/P3 -> "Bilmiyorum.", same
probe text) the P1 expert answers "Tira" on P1 and all three variants and refuses
P2/P3 - the v2 text leak is closed and the variant answers are attributable to vision.
Routed: P1 serves, P2 abstains; KLD 0.018; canary clean. First image-conditioned VLM
delta.

## Text update retrain (done): `ledger_update_retrain.py`

All seven checks pass: add p3 ("sütsüz", KLD 0.0167) -> update (revoke + retrain
"sütlü", KLD 0.0145) -> revoke restores the empty-state hash bitwise; the replace
transaction leaves no residue. The last untested text path is now measured.

## VLM controller with grounded experts (done): `vlm/vlm_controller_contrast.py`

All eight checks pass: same UCB trace, experts 4 (KLDs 0.011/0.021/0.011/0.005), final
4/4, canary clean - plus no leak: every expert answers "Bilmiyorum." on its negative
panels, so the stack is image-conditioned end to end.

## Next (2026-10-06, review round)

Review items: (1) **strong-RAG gate PASSED** (instruct 0.837 vs ours 0.999 at N=1000).
(2) **router v3 DONE** (fuzzy entity match, CPU-validated): typos/lower/space
0->1.00, partial 0->0.80, pronoun still abstains (1.00); no regression on the
normal path (probe/paraphrase 1.00, distractor abstention 1.00). Pilot re-validation
with v3 owed at the next GPU run. (3) official EasyEdit baselines
(GRACE/WISE/MELO, MEMIT/AlphaEdit) - pending. (4) metric completion pinned (revoke
n >= 100; thresholds owed at the next full ours run). (5) **capacity DONE - one
jointly-trained delta carries 256 facts at full efficacy (seeded: k=64 0.984 /
128 1.00 / 256 1.00; KLD <=0.007)**; the summed collapse is an additivity artifact,
not a capacity limit; leakage 0.30/1.00 recorded with a suspected artifact (not
base-referenced + language-target collisions) - re-check pinned. LoRA+ adopted
per-fact only (grouped unstable at 8x B-lr, §48; per-fact adoption withdrawn in §83,
held-out D rejects 70% of rank-16 LoRA+ adapters); follow-up pinned: grouped experts
(~256 facts/delta, coarse router) + seeds/CIs. (6) zsRE N=1000 - stopped on request at the 100/1000 checkpoint (resumable with the
same chunked wrapper).

## Files

- Text side (text/): `stream.py` facts/fillers; `harness.py` model+chat+LoRA;
  `ledger.py` DeltaStore (add/revoke/propose_and_commit/answer_routed/embed);
  `ledger_metrics.py` G3/G5; `ledger_router.py` separation; `ledger_embedder.py` MiniLM
  router; `ledger_organ.py` invariants; `ledger_controller.py` v0; `ledger_bandit.py`
  controller v1 (rule/eps/ucb/repair); `ledger_session.py` cross-session hybrid;
  `ledger_para_holdout.py`; `ledger_atomic_fail.py`; `ledger_c6_v2.py`;
  `ledger_update_retrain.py`; `mechanisms.py`+`run.py` the three-mechanism mesa.
- Confirmatory (confirm/): `facts.py` nonce generator; `external.py` CounterFact/zsRE
  adapters; `pilot.py` arms/metrics/chunked runs; `router_eval.py` CPU router compare.
- VLM side (vlm/): `vlm_core.py` shared helpers (harness, training, embeddings, scenes);
  `vlm_mirror.py`+`vlm_mirror2..5.py` the v0/v1/v2/v3 record runs; `vlm_keys.py` key
  comparison; `vlm_ledger.py` VlmDeltaStore; `vlm_controller.py`; `vlm_controller_contrast.py`;
  `vlm_update_unlearn.py`; `vlm_variants.py`; `vlm_contrast.py` contrast-pair expert.

## Environment (NixOS quirks, essential)

```bash
export LD_LIBRARY_PATH=/nix/store/38v10xhwhypb747h3z4c2i0a19hkiwx2-nvidia-x11-615.71.09/lib
export TRITON_LIBCUDA_PATH=$LD_LIBRARY_PATH     # triton wants /sbin/ldconfig
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
.venv/bin/python experiments/sandbox/live_learning/<dir>/<script>.py
```

GPU is an 8 GB RTX 5060 shared with the Counterpart project (check `nvidia-smi`
before 1.5B runs; 0.5B fits always). Models cached: Qwen2.5-0.5B/1.5B-Instruct,
Qwen3-VL-2B-Instruct, DINOv2-base, CLIP ViT-B/32 (laion); `sentence-transformers`
installed (MiniLM multilingual cached).

## Frozen (2026-10-09) - confirmatory phase closed

All review items are measured at N=1000 and recorded: strong-RAG gate PASSED
(0.837 vs 0.999); official GRACE/WISE baselines (SS54/63, including the WISE
merge-lifecycle follow-up); metric completion (SS56: revoke n=100/return/retain),
canary KLD (SS59), provenance (SS62, 1.00); zsRE N=1000 (SS58); capacity corrected
(SS60/61); router v3 (SS51/52). Consolidated one-pager:
docs/LIVING_MODEL_CONFIRMATORY_SUMMARY.md. Nothing pushed; latest commits on main.
Open: paper identity decision (editing vs systems/guarantee). Optional leftovers:
positioning appendix refresh with the corrected numbers; WISE raw-format alignment;
grouped experts + coarse router build.

Paper 1 (draft v0): full IEEEtran two-column draft in paper/ (main.tex + tables/
T1-T5 + figures/F1). Build: cd paper && mkdir -p build && nix run nixpkgs#tectonic
-- main.tex -o build. All sections written; only author/title TODO.

## 2026-10-10: routed re-evaluation (SS64) and paper rewrite

The aggregate efficacy of eval_ours was gold-expert conditioned (probe served by its own
expert whenever the gate fired). `confirm/routed_eval.py` re-evaluated both N=1000 stores
end to end (SS64): cf 0.997 / zsRE 0.994 routed efficacy; retain 0.9967 / 0.9922. Paper 1
rewritten around the transactional framing (paper/main.tex; numbers from
paper/make_numbers.py). Open, pinned as next runs: tau relaxation for exact-entity
queries (CF paraphrase), revoke-by-content for duplicate entries, held-out canary set.

## 2026-10-11: revisions after the external review (SS65-SS74)

Locality on hard cases (SS65): CF neighborhood (E2) and other-relation prompts (E3) added;
v3 leaked in 34.6% of E3. Router v4 (`confirm/router_v4.py`, SS66): complete-subject
match, clause scoping, subject-masked relation keys, tau 0.631 by Youden J on a disjoint
dev split. Re-evaluation of the saved stores (`confirm/v4_eval.py`, SS67/68): CF
paraphrase 0.669 adapter / 0.629 note / 0.803 both; removal complete on CF; tiered store
(adapter only if the note fails at write time) needs adapters for 16.2% / 20.6%.
Held-out canary battery (`confirm/canary_eval.py`, SS69): kappa 0.968, in-sample D
understates ~17x; a wrong route keeps only 72% of correct answers.
Leakage experiments, all predictions on leakage missed: subject-local KL anchors
(`confirm/local_anchor.py`, SS70) trade accuracy for leak; notes leak too
(`confirm/serving_locality.py`, SS71); store-key contrast (router v5, SS72) and a
base-model Yes/No check (`confirm/router_v6_eval.py`, SS73) lie on the threshold's curve;
`confirm/relevance_eval.py` (SS74) compares scores on dev (MiniLM similarity best) and
sets the default threshold 0.757 (CF dev FPR <= 5%): CF paraphrase (both) 0.589, E3 leak
0.063, zsRE paraphrase 0.956. Paper rewritten around these results (paper/main.tex,
numbers from paper/make_numbers.py). Open: relation discrimination (encoder, typed keys
or a relation schema); nothing committed.
SS75 (2026-10-11): relation scorers x generated keys (`confirm/gen_keys.py`,
`confirm/router_v7.py`, `confirm/router_v7_select.py`, `confirm/v7_eval.py`). Selected on
dev: all-mpnet-base-v2 + 3 base-model rewrites per edit prompt, theta 0.693. Test: CF
paraphrase (both) 0.620, E3 leak 0.050, zsRE paraphrase 0.960 - better than the SS74
default on both axes but below the pinned 0.65 bar, so the default stays. Generated keys
give most of the gain; encoders differ little; the quora cross-encoder is worst.
SS76 (2026-10-11): relation encoder trained offline (`confirm/train_relation_encoder.py`,
all-mpnet-base-v2, 7500 triplets, 11 CF relations held out, 45 s; model in
results/live_learning/confirm/relation_encoder_mpnet/, untracked). Default router now:
theta 0.750 (CF dev FPR <= 5%). CF paraphrase (both) 0.891, E3 leak 0.043; zsRE
paraphrase 0.982. Split (`confirm/relenc_split.py`): seen relations route 0.994 and
leak 0.023; held-out relations route 0.747 and leak unchanged. Open: new relations
(retraining changes all keys); nothing committed.
SS77 (2026-10-11): encoders trained on base-model templates for 1785 Wikidata properties
(`confirm/train_relation_encoder_wiki.py`; A without CounterFact relations, B = SS76 +
Wikidata). B: held-out paraphrase routing 0.750 (SS76 0.747), held-out leak 0.059
(unchanged), overall 0.890 / 0.047; three of four predictions missed, SS76 stays default.
A (pure transfer): CF paraphrase routing 0.648 vs frozen mpnet 0.607, gain only on the 23
relations, none on the 11 held out. Remaining held-out leaks are near-neighbor relation
pairs. Open: learning such boundaries needs examples of the pair.
SS78 (2026-10-11): write-time negative keys from the base model (`confirm/gen_negkeys.py`,
`RouterV10` in `confirm/router_v7.py`, `confirm/router_v10_select.py`): dev calibration
gives the same TPR with and without negatives; held-out E3 routed unchanged (0.059).
Negatives ask for unrelated attributes, not the confusable neighbour. End-to-end eval
not run (deviation recorded). SS76 stays default.
SS79/§82 (2026-10-19): template-disjoint split (`confirm/relenc_template_split.py`): the
trained encoder gains as much on unseen phrasings as on seen ones (Delta_B/Delta_A 0.96);
its threshold routes 7.8-9.3% of other-relation prompts outside the calibrated phrasings
(frozen mpnet ~3%).
SS81-SS87/§81-§89 (2026-10-19/20): adapter size (`confirm/adapter_size.py`,
`confirm/rank2_confirm.py`, `confirm/rank2_fresh.py`). int8 storage of rank-16 adapters
keeps answers (2.3 MB). Rank-16 LoRA+ fails the held-out kappa (70% above). Adopted for
new adapters (SS87): rank 2, q/v, all layers, LoRA+ (A 3e-4, B 2.4e-3), 16 passes, KL
anchor, stored in int8 = 373 KB per fact; it matches rank-16 baseline adapters on 279
fresh adapter facts. The N=1000 stores keep rank 16.
SS85/§85 §88 (2026-10-20): natural other-relation questions by SmolLM3-3B
(`confirm/natural_e3.py`): default router routes 0.2% (unrelated) vs 31% (near-neighbour)
of them, leak with adapter+note 28.8% on near neighbours (automatic rule). Labels
(§90 §91, made by the analysing model at the author's request, blind to the router):
59% of the default router's automatic leaks are correct answers (P5 fails), corrected
leak 11.7% near neighbours, 5.9% overall (`natural_e3_labels_model.json`).
SS92/§92 §93 (2026-10-20): LoReFT and DiReFT per-fact interventions (`confirm/reft_compare.py`,
own forward hooks, last 8 prompt positions). On N=50 three of five reach the paraphrase
limit (rank-2 LoReFT 0.86 at 172 KB) but 82-100% of facts exceed the held-out kappa (mean
D 1.7-5.6 vs 0.45 for rank-2 LoRA+); in-sample D stays low. No candidate; rank-2 LoRA+
int8 stays. Bugs found on the way: AdamW weight decay zeroes the orthogonal
parametrisation (R -> 0); parametrised modules need gc.collect() per training.
SS94/§94 §95 (2026-10-26/27): both N=1000 stores rebuilt with the rank-2 int8 adapter
(`confirm/store_r2.py`, `v7_eval.py --store r2`; cf/zsre_n1000_r2.ckpt pinned in the
manifest; padded into the rank-16 layout, exact in fp32, bf16 logits differ by 1-3 ulps).
All 2000 pass the gate on the first training. Serving within 0.01 of rank 16 on both
datasets (CF paraphrase both 0.885 vs 0.891, zsRE 0.975 vs 0.982), leak and removal
unchanged, pooled held-out share above kappa 5.4% vs 4.45%. Wrong route keeps 0.675 vs
0.72 (CI of the paired difference [-0.095, 0.005]), below the 0.69 limit: rule fails
on (v), P5 fails. The paper keeps rank 16 as the main build and reports rank 2 beside
it. Open: a larger wrong-route sample.
