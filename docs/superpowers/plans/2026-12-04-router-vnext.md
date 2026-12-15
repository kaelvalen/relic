# RELIC Router vNext Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build RELIC's incremental, morphology-aware, two-stage multilingual router (`RouterVNext`) with `O(|q|)` subject lookup, Turkish inflection handling, write-time rewrite persistence, frozen cross-encoder verification, `Ledger` `format: 3` / `state-hash-v3` integration, and a pre-registered routing-only evaluation runner.

**Architecture:** Stage 1 replaces linear subject/vocabulary scanning with an incremental inverted + SymSpell prefix-delete `SubjectIndex` (`relic/router_index.py`) that returns 0 candidates in `< 1 ms` for unknown subjects (zero neural calls on MMLU/ARC). Stage 2 (`relic/verifier.py`, `TwoStageRouter` in `relic/router.py`) scores all `1..K` (`K = 8`) subject-matched candidates independently using a frozen multilingual cross-encoder (`bge-reranker-v2-m3` or plural-safe `mDeBERTa-v3-base-mnli-xnli`) reading full stored facts (`teach` + `answer` + duplicate `phrasings`), falling back to an optional multilingual bi-encoder shortlist only for hub entities (`> K` facts). `Ledger` (`relic/ledger.py`) gates all new behavior behind `router_mode="vnext"` (`format: 3`, `state-hash-v3`) so `router_mode="legacy"` and entries 1-159 remain bit-for-bit reproducible.

**Tech Stack:** Python 3.10+, PyTorch, Transformers, Sentence-Transformers (`CrossEncoder`, `SentenceTransformer`), NumPy, Pytest, Ruff (`0.16.8`), Black (`26.5.1`).

**Spec:** [docs/superpowers/specs/2026-12-04-router-vnext-design.md](file:///home/kael/relic/docs/superpowers/specs/2026-12-04-router-vnext-design.md)

## Global Constraints

- **Proposition 1 (Identity):** `state_hash` and `Serve` depend strictly on the active entry set; tie breaking is strictly by content tuple `(norm_subject, key_text, fid)`, never insertion order.
- **Proposition 2 (Locality):** Router has zero parameters trained on stored facts; every Stage-2 candidate is scored independently; adding/removing entry `i` cannot change routing for queries whose matched subject is not `s_i` or its aliases.
- **Proposition 3 (Atomicity):** Failed `commit`, `write`, or `retract` leaves entries, `rewrites`, `SubjectIndex`, and `log` unchanged.
- **Zero neural calls on unknown subjects:** `0` verifier/scorer calls and `0 / 1000` routed on MMLU/ARC; `< 1 ms` median latency on non-matching queries; `<= 30 ms` median on GPU for subject-matched queries.
- **Hardware budget:** Stage-2 verifier weights `<= 1.5 GB` in fp16 on single shared 8 GB RTX 5060 alongside Qwen2.5-1.5B-Instruct (~3 GB bf16).
- **Backward compatibility:** `RouterV4`, `RouterV5`, `RouterV7`, `RouterV10`, `normalize()`, `format: 1`, `format: 2`, `state-hash-v2`, and all runners up to entry 159 remain untouched and reproducible.
- **Promotion bar (author-pinned):** EN paraphrase paired lower bound `>= -0.01` vs `relenc`; MMLU/ARC `0 / 1000`; BMIKE EN question recall gain lower bound `>= +0.15`; BMIKE TR AUROC (EN-only store) gain lower bound `>= +0.30` and TR recall (with TR aliases) `>= 0.75`; E142 legit-vs-leak AUROC gain lower bound `> 0` and E137 fresh near-leak `< relenc + RELATION_TAU`; median latency `<= 30 ms` GPU / `< 1 ms` non-routed.
- **Code style & hygiene:** `ruff check` and `black --check` pass; no AI attribution anywhere.

## Review Focus

1. **NFD decomposed Turkish input (`"I\u0307stanbul"` / `"i\u0307"`):** Normalization changes string length; spans must map back to exact original query character offsets so `clause_with_span` and `relation_text` never slice shifted indices. *(Pinned in Task 1.)*
2. **Shared subject/token refcounting on `SubjectIndex.remove()`:** Removing one of two entries sharing a subject or vocabulary token must keep the remaining entry searchable, while removing the last entry must purge `_by_subject`, `_token_to_subjects`, and `_delete_index` completely. *(Pinned in Task 1.)*
3. **Multi-word Turkish subject with suffix + adjacent punctuation (`"Avrupa Birliği'nin başkenti nedir?"`, `"İstanbul'da, hava güzel."`):** Exact span, clause boundary, and suffix matching must align cleanly without spilling across clauses or dropping the match. *(Pinned in Task 1.)*
4. **Hub entity (`len(candidates) > K`) without a `shortlist_scorer` and tied shortlist scores:** `TwoStageRouter` must handle `shortlist_scorer=None` deterministically (passing all candidates directly to Stage 2 in content order without crashing or dropping facts) and break shortlist ties strictly by content order when a `shortlist_scorer` is provided. *(Pinned in Task 3.)*
5. **`Ledger.retract()` failure rollback with live `SubjectIndex` and `rewrites`:** An exception mid-retract must restore `self.rewrites` and resynchronize `SubjectIndex` to the exact pre-retract state. *(Pinned in Task 4.)*

---

## File Structure

- **Create `relic/router_index.py`:** `normalize_with_map`, `normalize_v2`, `TURKISH_SUFFIXES`, `strip_turkish_suffix`, `SubjectIndex` (incremental inverted token + SymSpell prefix-7 delete index + Turkish morphology).
- **Create `relic/verifier.py`:** `FactVerifier` protocol, `format_fact_text`, `format_nli_pair`, `RerankerVerifier`, `NliVerifier`, `is_turkish_query`, `LangSplitScorer`, `VERIFIERS`, `make_verifier`.
- **Modify `relic/router.py`:** Add `TwoStageRouter`, index-backed `resolve_reference` support, and re-export `SubjectIndex`, `normalize_v2`, `FactVerifier`, `RerankerVerifier`, `NliVerifier`, `LangSplitScorer`, `make_verifier`.
- **Modify `relic/ledger.py`:** Add `router_mode="legacy" | "vnext"`, `verifier`, `shortlist_k`, `morphology`, `use_rewrites_in_verifier`, `shortlist_scorer`, `rewrites` lifecycle, incremental `SubjectIndex` maintenance, `vnext` `slot()`, `format: 3` & `state-hash-v3`, and `Ledger.from_file(..., verifier=None)`.
- **Create `tests/test_router_index.py`:** Unit, `RouterV4` parity, Turkish morphology, anti-prefix, Proposition 1/2, and `N = 100,000` scale latency tests.
- **Create `tests/test_router_vnext.py`:** Unit tests for `FactVerifier` formatting/batching, `TwoStageRouter`, `Ledger` `vnext` lifecycle/durability/rollback, and evaluation runner smoke check.
- **Create `experiments/sandbox/live_learning/confirm/router_vnext_eval.py`:** Pre-registered routing-only evaluation runner across all 4 arms, all datasets, both BMIKE-53 columns, latency, and automated promotion-rule verification.
- **Modify `docs/LIVING_MODEL_CONFIRMATORY_PREREG.md`:** Append draft pre-registration entry for Router vNext routing study (`TODO(author)` for predictions only).

---

### Task 1: Normalization, Turkish Morphology & Incremental `SubjectIndex`

**Files:**
- Create: `relic/router_index.py`
- Test: `tests/test_router_index.py`

**Interfaces:**
- Consumes: `relic.router._osa`, `relic.router._token_close`, `relic.router.clause_with_span`, `relic.router.key_text`, `relic.router.usable_aliases`
- Produces:
  - `normalize_with_map(text: str) -> tuple[str, list[int]]` (normalized string and `norm_to_orig` char index map of length `len(norm) + 1`, where `norm_to_orig[i]` is the start offset in `text` and `norm_to_orig[-1] == len(text)`)
  - `normalize_v2(text: str) -> str`
  - `TURKISH_SUFFIXES: tuple[str, ...]`
  - `strip_turkish_suffix(token: str) -> list[str]` (candidate stems of length `>= 4` after stripping a matching suffix of length `1..6`)
  - `class SubjectIndex`:
    - `__init__(self, morphology: bool = True, prefix_len: int = 7)`
    - `add(self, fid: str, entry: dict, phrasings: Sequence[str] = (), rewrites: Sequence[str] = ()) -> None`
    - `remove(self, fid: str) -> None`
    - `update_phrasings(self, fid: str, phrasings: Sequence[str]) -> None`
    - `candidates(self, query: str) -> tuple[list[str], list[tuple[int, int]]]` (returns content-ordered `(fids, orig_spans)`)
    - `entries_for_exact_subject(self, subject: str) -> list[str]` (content-ordered `fids` matching `normalize_v2(subject).strip()`)
    - `exact_named_entries(self, text: str) -> list[str]` (exact word-boundary subject/alias matches in `text`, for pronoun resolution)
    - `get_entry(self, fid: str) -> dict`
    - `get_phrasings(self, fid: str) -> list[str]`
    - `get_rewrites(self, fid: str) -> list[str]`
    - `subject_of(self, fid: str) -> str`
    - `__len__(self) -> int`

- [ ] **Step 1: Write failing tests for normalization, Turkish morphology, anti-prefix safety, parity, refcounting, and scale**

Create `tests/test_router_index.py` covering:
- `test_normalize_v2_folds_turkish_dotted_and_dotless_i`: asserts `normalize_v2("İstanbul")` == `"istanbul"`, `normalize_v2("Irak")` == `"irak"`, `normalize_v2("İstanbul-Irak")` == `"istanbul irak"`, `normalize_v2("Diyarbakır")` == `"diyarbakir"`, and `normalize_v2("Işıklı-Köy")` == `"işikli köy"` (`İ`, `ı`, `I` fold to `i`; `ç`, `ğ`, `ö`, `ş`, `ü` stay intact).
- `test_nfd_decomposed_turkish_span_maps_to_original_query` *(Review Focus #1)*: given `q = "I\u0307stanbul'da hava guzel. Ankara uzakta."` and entry subject `"İstanbul"`, `candidates(q)` returns `(["f1"], [(0, 9)])` (exact span of `"I\u0307stanbul"` in `q`) and `clause_with_span(q, span)[0]` == `"I\u0307stanbul'da hava guzel."`.
- `test_turkish_apostrophe_and_unapostrophed_suffixes`: `"Paris'te ne var?"`, `"Darrieux'nün anadili nedir?"`, `"İstanbulda yaşayanlar"`, `"Almanyanın başkenti"` all match their respective stored subjects (`"Paris"`, `"Darrieux"`, `"İstanbul"`, `"Almanya"`).
- `test_multiword_turkish_subject_with_suffix_and_clause_scoping` *(Review Focus #3)*: `"Avrupa Birliği'nin başkenti nedir? Diğer cümle."` and `"İstanbul'da, hava güzel."` return exact subject spans and first clause only.
- `test_english_anti_prefix_guards`: stored subjects `"Rome"` and `"Iran"` must return `([], [])` on `"Who wrote Romeo and Juliet?"` and `"Iranian cinema is famous."`.
- `test_exact_beats_suffix_beats_fuzzy_and_longer_wins`: `"Paris Hilton"` outranks `"Paris"` on `"Paris Hilton's dog"`; exact `"Robert Smith"` outranks fuzzy `"Roberta Smith"`; suffix match uses stem length (not inflected length) so `"Almanya"` does not outrank `"Almanyanın"` if both exist.
- `test_remove_refcounts_shared_subjects_and_tokens` *(Review Focus #2)*: add `f1`, `f2` both on `"Paris"` and `f3` on `"Paris Hilton"`; `remove("f1")` keeps `f2` and `f3` routable; `remove("f2")` removes `"paris"` from `_by_subject` while keeping `"paris"` token in `_token_to_subjects` for `f3`; `remove("f3")` leaves `_by_subject`, `_token_to_subjects`, and `_delete_index` completely empty.
- `test_insertion_order_invariance`: inserting 50 overlapping subjects in two reversed/shuffled orders produces identical `candidates(q)` lists for all queries.
- `test_parity_with_router_v4`: build `RouterV4` (using a stub encoder) and `SubjectIndex(morphology=False)` on 100 diverse facts (multi-word, typos, aliases, prefixes, ties) and assert identical candidate IDs and spans on 200 queries (exact, typo, alias, partial, non-matching).
- `test_scale_100k_lookup_and_incremental_mutation`: populate `SubjectIndex` with `100_000` synthetic 2-word subjects; assert median lookup over 200 queries (100 hit + 100 miss) `< 5 ms` (CI-safe ceiling; target `< 1 ms` on local workstation) and median incremental `add` + `remove` `< 1 ms`.

- [ ] **Step 2: Run tests to verify they fail**

Run: `.venv/bin/python -m pytest tests/test_router_index.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'relic.router_index'`

- [ ] **Step 3: Implement `relic/router_index.py`**

Implement:
- `normalize_with_map(text: str) -> tuple[str, list[int]]`: single-pass character folding mapping `İ`, `ı`, `I` -> `i`; `-`, `_` -> `" "`; skipping combining dot `\u0307` immediately following `i`/`I` while preserving `norm_to_orig` offsets; fast path when ASCII/NFC without combining marks. `normalize_v2(text)` returns `normalize_with_map(text)[0]`.
- `TURKISH_SUFFIXES`: deterministic tuple of Turkish inflectional endings (length 1-6, normalized with `ı -> i`: e.g. locative/ablative/genitive/dative/accusative/instrumental/plural/possessive/copula forms like `da, de, ta, te, dan, den, tan, ten, nin, nun, nün, in, un, ün, ya, ye, yi, yu, yü, la, le, lar, ler, dir, dur, dür, tir, tur, tür, dakı/daki, deki, taki, teki, larin, lerin, larda, lerde, lardan, lerden, si, su, sü, sinin, sunun, sünün, nda, nde, ndan, nden`, etc., sorted longest-first).
- `strip_turkish_suffix(token: str) -> list[str]`: returns deduplicated candidate stems `s` with `len(s) >= 4` where `token.endswith(suf)` and `1 <= len(suf) <= 6`.
- `SubjectIndex`:
  - Maintains `_entries`, `_phrasings`, `_rewrites`, `_content` (content sort key `(norm_subj, key_text(probe, subject), fid)`), `_by_subject`, `_entry_subjects`, `_subject_tokens`, `_token_to_subjects`, `_token_refcount`, and `_delete_index` (SymSpell prefix-7: for each stored token with `len >= 4`, index 1-deletes of `tok[:prefix_len]` and, if `len >= 6`, 2-deletes of `tok[:prefix_len]`; maintain refcount per token so `remove()` purges zero-refcount tokens from `_token_to_subjects` and `_delete_index`).
  - `candidates(query)`:
    1. `qn, cmap = normalize_with_map(query)`, tokenize `qn` with `r"[^\W_]+"`.
    2. For each query token `q_tok`, gather matching stored tokens from exact `_token_to_subjects`, `strip_turkish_suffix(q_tok)` (when `morphology=True`), and SymSpell deletes of `q_tok[:prefix_len]` verified via `_token_close`.
    3. Collect candidate subjects whose tokens are all in the matched token set (using smallest posting list first) plus any single/multi-word subject present verbatim on word boundaries.
    4. Verify consecutive alignment on each candidate subject, computing `(matched_span_len, match_tier)` where `tier = 2` exact word-boundary, `tier = 1` final-token Turkish suffix (using stem length as `matched_span_len`), `tier = 0` fuzzy OSA. Map normalized `(start, end)` back via `(cmap[start], cmap[end])`.
    5. Return all entries of top-ranked subjects sorted by `(self._content[fid], fid)`.
  - `entries_for_exact_subject(subject)`: normalizes via `normalize_v2(subject).strip()`, looks up `_by_subject` in `O(1)`, returns content-ordered `fids`.
  - `exact_named_entries(text)`: returns `fids` from `candidates(text)` whose matched tier is `2` (exact word-boundary match only).

- [ ] **Step 4: Run tests and verify they pass**

Run: `.venv/bin/python -m pytest tests/test_router_index.py -v`
Expected: PASS (all tests including `RouterV4` parity and 100k scale benchmark)

- [ ] **Step 5: Commit**

```bash
git add relic/router_index.py tests/test_router_index.py
git commit -m "feat(router): add incremental morphology-aware SubjectIndex"
```

---

### Task 2: `FactVerifier`, `RerankerVerifier`, `NliVerifier` & `LangSplitScorer`

**Files:**
- Create: `relic/verifier.py`
- Test: `tests/test_router_vnext.py`

**Interfaces:**
- Consumes: `relic.router.BiScorer`, `relic.router.make_scorer`
- Produces:
  - `format_fact_text(entry: dict, phrasings: Sequence[str] = (), rewrites: Sequence[str] = (), use_rewrites: bool = False) -> str`
  - `format_nli_pair(clause: str, entry: dict, phrasings: Sequence[str] = (), rewrites: Sequence[str] = (), use_rewrites: bool = False) -> tuple[str, str]` (returns `(premise, hypothesis)`)
  - `class FactVerifier` (Protocol / base):
    - `model_id: str`
    - `revision: str | None`
    - `config_id(self) -> str`
    - `score_batch(self, items: list[dict]) -> list[float]` — each item is `{"clause": str, "entry": dict, "phrasings": list[str], "rewrites": list[str]}`
  - `class RerankerVerifier(FactVerifier)`: `__init__(self, model_id: str = ..., revision: str | None = ..., device: str = "cuda", fp16: bool = True, use_rewrites: bool = False)`
  - `class NliVerifier(FactVerifier)`: `__init__(self, model_id: str = ..., revision: str | None = ..., device: str = "cuda", fp16: bool = True, use_rewrites: bool = False, mode: str = "entailment")`
  - `is_turkish_query(text: str) -> bool`
  - `class LangSplitScorer`: `__init__(self, en_scorer, tr_scorer, force_lang: str | None = None)` with `sims(self, query: str, keys: list[str]) -> list[float]`
  - `VERIFIERS: dict[str, tuple[str, str, str | None]]`
  - `make_verifier(name: str, device: str = "cuda", **kwargs) -> FactVerifier`

- [ ] **Step 1: Write failing tests in `tests/test_router_vnext.py` for verifiers and `LangSplitScorer`**

Add tests (pure CPU, no HF downloads — monkeypatch `CrossEncoder` / use fake score predictors):
- `test_format_fact_text_includes_sorted_phrasings_and_optional_rewrites`: verifies canonical sorting of `phrasings`, deterministic output regardless of phrasing order, that `rewrites` are excluded when `use_rewrites=False` and included canonically when `use_rewrites=True`, and that `entry["teach"]` + `entry["answer"]` are present.
- `test_format_nli_pair_uses_plural_safe_hypothesis`: verifies `premise` contains `entry["teach"]` (and sorted `phrasings` when non-empty) and `hypothesis` is `f'"{answer}" is a correct answer to: {clause}'` (NOT `"The answer to the question ... is ..."`).
- `test_reranker_verifier_scores_independently_with_sigmoid_and_cache`: monkeypatches `CrossEncoder.predict` to return raw logits `[2.0, -2.0]`; verifies sigmoid probabilities in `(0, 1)`, identical score for candidate A regardless of whether candidate B is present in the batch, and repeated `(clause, fact_text)` hits internal cache without calling `predict` again.
- `test_nli_verifier_extracts_entailment_and_entail_minus_contra`: monkeypatches `CrossEncoder` with `config.id2label = {0: "contradiction", 1: "neutral", 2: "entailment"}` and verifies both `mode="entailment"` and `mode="entail_minus_contra"`.
- `test_verifier_config_id_includes_model_revision_and_mode`: changing `model_id`, `revision`, `mode`, or `use_rewrites` produces a different `config_id()`.
- `test_is_turkish_query_and_lang_split_scorer`: verifies `is_turkish_query("Fransa'nın başkenti neresidir?")` is `True`, `is_turkish_query("What is the capital of France?")` is `False`, `is_turkish_query("Paris nerede?")` (no diacritics, Turkish stopword `"nerede"`) is `True`, and `LangSplitScorer` dispatches to `en_scorer` vs `tr_scorer` (and respects `force_lang` for oracle diagnostic).

- [ ] **Step 2: Run tests to verify they fail**

Run: `.venv/bin/python -m pytest tests/test_router_vnext.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'relic.verifier'`

- [ ] **Step 3: Implement `relic/verifier.py`**

Implement:
- `format_fact_text`: starts with `teach = entry["teach"].strip()`; uniformly appends `f" (Answer: {entry['answer']})"`; appends `" | Also: " + "; ".join(f"{p} -> {entry['answer']}" for p in sorted(set(phrasings)))` when `phrasings` is non-empty; if `use_rewrites` and `rewrites`, appends `" | Rewrites: " + "; ".join(sorted(set(rewrites)))`.
- `format_nli_pair`: `premise = entry["teach"].strip()` plus `"".join(f" Alternate phrasing: {p} ({entry['answer']})." for p in sorted(set(phrasings)))` (and rewrites if `use_rewrites`), `hypothesis = f'"{entry["answer"]}" is a correct answer to: {clause}'`.
- `RerankerVerifier`: loads `CrossEncoder(model_id, revision=revision, device=device, automodel_args={"torch_dtype": torch.float16} if fp16 and device != "cpu" else {})`; applies logistic sigmoid `1 / (1 + exp(-x))` to raw logits; caches `(clause, fact_text) -> float`; resolves `self.revision` from `getattr(model.model.config, "_commit_hash", revision)`.
- `NliVerifier`: loads `CrossEncoder` with `id2label` case-insensitive lookup for `"entailment"` and `"contradiction"`; computes softmax probabilities; returns `p[entail]` (or `p[entail] - p[contra]` when `mode="entail_minus_contra"`); caches `(premise, hypothesis) -> float`.
- `is_turkish_query(text)`: returns `True` if `text` contains any Turkish-specific character in `çğıöşüÇĞİÖŞÜ` OR contains a word token in a compact Turkish interrogative/function-word set (`{"nedir", "nerede", "neresi", "neresidir", "hangi", "kimdir", "kimin", "kac", "nasil", "neden", "icin", "olan", "bir", "veya", "ilgili", "hakkinda"}`).
- `VERIFIERS = {"bge_m3": ("reranker", "BAAI/bge-reranker-v2-m3", None), "mdeberta_nli": ("nli", "MoritzLaurer/mDeBERTa-v3-base-mnli-xnli", None)}`.

- [ ] **Step 4: Run tests to verify they pass**

Run: `.venv/bin/python -m pytest tests/test_router_vnext.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add relic/verifier.py tests/test_router_vnext.py
git commit -m "feat(router): add multilingual FactVerifier implementations and LangSplitScorer"
```

---

### Task 3: `TwoStageRouter` & Index-Backed Reference Resolution

**Files:**
- Modify: `relic/router.py` (append `TwoStageRouter`, update `resolve_reference` to use `exact_named_entries` when available, re-export `SubjectIndex`, `normalize_v2`, `FactVerifier`, `RerankerVerifier`, `NliVerifier`, `LangSplitScorer`, `make_verifier`)
- Test: `tests/test_router_vnext.py`

**Interfaces:**
- Consumes: `relic.router_index.SubjectIndex`, `relic.router_index.normalize_v2`, `relic.verifier.FactVerifier`, `relic.router.clause_with_span`, `relic.router.key_text`, `relic.router.relation_text`
- Produces:
  - `class TwoStageRouter`:
    - `__init__(self, index: SubjectIndex, verifier: FactVerifier, tau: float, relation_tau: dict[str, float] | None = None, shortlist_scorer=None, shortlist_k: int = 8)`
    - `candidates(self, query: str) -> tuple[list[str], list[tuple[int, int]]]`
    - `score(self, query: str) -> tuple[list[str], list[float]]`
    - `route(self, query: str) -> tuple[str | None, float]` (returns `(fid or None, score)`)
    - `score_entry(self, query: str, fid: str, span: tuple[int, int] | None = None) -> float`
    - `add(self, fid: str, entry: dict, phrasings=(), rewrites=()) -> None`
    - `remove(self, fid: str) -> None`
    - `update_phrasings(self, fid: str, phrasings) -> None`
  - `resolve_reference(query: str, history, router) -> str` (works with both legacy `RouterV4`/`RouterV7` and `TwoStageRouter`!)

- [ ] **Step 1: Write failing tests in `tests/test_router_vnext.py` for `TwoStageRouter` and `resolve_reference`**

Add tests using a deterministic `FakeVerifier` (tracks call counts and scores from a lookup table):
- `test_two_stage_zero_verifier_calls_on_unknown_subject`: query with no stored subject returns `(None, 0.0)` and `verifier.calls == 0`.
- `test_two_stage_passes_up_to_k_candidates_directly_without_shortlist`: store 3 entries on `"Ann"`, pass `shortlist_scorer=None`, `shortlist_k=8`; `route()` scores all 3 in one `score_batch` call and picks the highest above `tau`.
- `test_two_stage_relation_tau_override_and_content_tie_break`: entry with `relation="P37"` uses `relation_tau["P37"]`; tied verifier scores pick the content-ordered first `fid` regardless of insertion order.
- `test_two_stage_proposition2_subject_disjoint_locality`: adding/removing entries for `"Bob"` changes zero scores or routing outcomes for queries about `"Ann"`.
- `test_hub_entity_shortlist_deterministic_and_missing_scorer_fallback` *(Review Focus #4)*: store 12 entries on `"United States"` (`shortlist_k=4`): (a) with a stub `shortlist_scorer`, only top-4 (ties broken by content order) reach `verifier.score_batch`, using `[probe, *phrasings, *rewrites]` as keys; (b) with `shortlist_scorer=None`, all 12 candidates pass directly to `verifier.score_batch` in content order (never silently dropping facts and never crashing).
- `test_resolve_reference_works_with_two_stage_router`: pronoun `"What is her mother tongue?"` with history `["Tell me about Danielle Darrieux."]` rewrites to `"What is Danielle Darrieux's mother tongue?"` via `TwoStageRouter` in `O(|turn|)`, and refuses rewrite if a more recent turn names an unknown capitalized person.

- [ ] **Step 2: Run tests to verify they fail**

Run: `.venv/bin/python -m pytest tests/test_router_vnext.py -v`
Expected: FAIL with `ImportError: cannot import name 'TwoStageRouter' from 'relic.router'`

- [ ] **Step 3: Implement `TwoStageRouter` and `resolve_reference` support in `relic/router.py`**

In `relic/router.py`:
- Keep `RouterV4`, `RouterV5`, `RouterV7`, `RouterV10`, `BiScorer`, `CrossScorer`, `normalize` completely unchanged.
- Update `_named_entries(text, router)` / `resolve_reference(query, history, router)` to check `if hasattr(router, "exact_named_subjects"): ...` (where `TwoStageRouter.exact_named_subjects(text)` returns `[self.index.subject_of(fid) for fid in self.index.exact_named_entries(text)]`), preserving 100% existing behavior for `RouterV4`/`RouterV7`.
- Implement `TwoStageRouter`:
  - `candidates(query)` delegates to `self.index.candidates(query)`.
  - `_shortlist(query, fids, spans)`: if `len(fids) <= self.shortlist_k` or `self.shortlist_scorer is None`, return `(fids, spans)`; otherwise compute max similarity of `relation_text(query, span)` over `[entry["probe"], *phrasings, *rewrites]` via `self.shortlist_scorer.sims`, select top `self.shortlist_k` preserving content order on ties.
  - `score(query)`: if `not fids`, return `([], [])`; run `_shortlist`, build `items` with `clause = clause_with_span(query, span)[0]`, call `self.verifier.score_batch(items)`, return `(fids, scores)`.
  - `route(query)`: pick first `argmax` over content-ordered `fids`, apply `self.relation_tau.get(entry.get("relation"), self.tau)`, return `(fid, best)` or `(None, best)`.
  - `score_entry(query, fid, span=None)`: scores a single active entry `fid` against `query` (using `clause_with_span(query, span)[0]` if `span` else `query`), used by `Ledger.slot()`.
- Re-export `SubjectIndex`, `normalize_v2`, `FactVerifier`, `RerankerVerifier`, `NliVerifier`, `LangSplitScorer`, `make_verifier`.

- [ ] **Step 4: Run tests to verify they pass**

Run: `.venv/bin/python -m pytest tests/test_router_vnext.py tests/test_router_index.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add relic/router.py tests/test_router_vnext.py
git commit -m "feat(router): add TwoStageRouter and index-backed pronoun resolution"
```

---

### Task 4: `Ledger` `router_mode="vnext"` Integration, `slot()`, `rewrites`, `format: 3` & `state-hash-v3`

**Files:**
- Modify: `relic/ledger.py`
- Test: `tests/test_router_vnext.py`, `tests/test_ledger.py`, `tests/test_ledger_integrity.py`

**Interfaces:**
- Consumes: `relic.router_index.SubjectIndex`, `relic.router.TwoStageRouter`, `relic.verifier.FactVerifier`
- Produces:
  - `Ledger.__init__(self, store, scorer=None, tau: float = 0.7501, slot_theta: float = 0.8985, duplicate_theta: float | None = None, relation_tau: dict | None = None, kappa: float = KAPPA, keep_history: bool = True, router_mode: str = "legacy", verifier=None, shortlist_k: int = 8, morphology: bool = True, use_rewrites_in_verifier: bool = False, shortlist_scorer=None)`
  - `Ledger.commit(self, fact: dict, delta: dict | None = None, rewrites: list[str] | None = None, **extra) -> dict`
  - `Ledger.from_file(cls, path, store, scorer=None, verifier=None, shortlist_scorer=None) -> Ledger`
  - `Ledger.rewrites: dict[str, list[str]]` (empty in `legacy` mode; populated by `write()` in `vnext` mode only when the winning rung uses rewrites)
  - File `"format": 3` and `"state-hash-v3"` when `router_mode == "vnext"` (`format: 2` and `state-hash-v2` unchanged when `router_mode == "legacy"`).

- [ ] **Step 1: Write failing tests in `tests/test_router_vnext.py` for `Ledger` in `router_mode="vnext"`**

Add tests (using `DeltaStore.__new__` + `FakeVerifier`, no GPU model needed):
- `test_vnext_ledger_requires_verifier_and_allows_scorer_none`: `Ledger(store, scorer=None, tau=0.6, slot_theta=0.85, router_mode="vnext", verifier=FakeVerifier())` succeeds; omitting `verifier` in `vnext` mode raises `ValueError`.
- `test_vnext_slot_uses_verifier_and_exact_subject_only`: same-answer write merges at `duplicate_theta == tau` (SS104), different-answer write replaces at `slot_theta`, Turkish `İ`/`ı` exact match finds the slot (`"İstanbul"` and `"istanbul"`), while fuzzy/suffix mismatch (`"Rome"` vs `"Romeo"`) does NOT merge.
- `test_vnext_write_stores_rewrites_only_when_winning_rung_uses_them`: monkeypatch `_rewrites` and ladder KLDs so (a) winning rung `A1` stores `led.rewrites["a"]`, and (b) winning rung `A0` (`rewrites=False`) leaves `led.rewrites["b"] == []`.
- `test_vnext_rewrites_not_inherited_on_update_and_restored_on_revoke`: update `a -> b` drops `a`'s rewrites from active `b` (keeping `a`'s snapshot in `history`); `revoke("b")` restores `a` with its original `rewrites` and restores exact `state_hash()`.
- `test_vnext_duplicate_phrasing_updates_verifier_input_and_retract_undoes_it`: duplicate write adds phrasing and updates live `SubjectIndex` incrementally (no full rebuild); `ask()` passes the phrasing to `FakeVerifier`; `retract(dup_id)` removes phrasing from `SubjectIndex` and restores exact `state_hash()`.
- `test_retract_failure_restores_rewrites_and_subject_index` *(Review Focus #5)*: monkeypatch `_replay` to raise `RuntimeError` during `retract("a")` on an entry with `rewrites` and a duplicate write; assert exception propagates, `led.rewrites`, `led.entries`, `led.state_hash()`, and `led.router.candidates(...)` all match the exact pre-retract state.
- `test_vnext_save_load_from_file_format3_and_hash_guards`: `save()` writes `"format": 3`; `Ledger.from_file(path, store, verifier=same_verifier)` loads and matches `state_hash()`; passing a verifier with a different `config_id()` raises `ValueError("state hash")`; tampering `rewrites` in the saved file raises `ValueError("state hash")`.
- `test_vnext_incremental_index_never_rebuilds_from_scratch_on_commit_or_revoke`: capture `id(led._vnext_router)` before `commit`, `update`, `revoke`, `retract`; assert the same `TwoStageRouter` / `SubjectIndex` object is mutated incrementally in place.

- [ ] **Step 2: Run tests to verify they fail**

Run: `.venv/bin/python -m pytest tests/test_router_vnext.py -v`
Expected: FAIL with `TypeError: Ledger.__init__() got an unexpected keyword argument 'router_mode'`

- [ ] **Step 3: Implement `router_mode="vnext"` in `relic/ledger.py`**

Carefully modify `relic/ledger.py` while keeping `router_mode="legacy"` 100% identical to existing behavior:
- Validate `router_mode in ("legacy", "vnext")`; in `"vnext"` require `verifier is not None`.
- Add `self.rewrites: dict[str, list[str]] = {}` and (in `"vnext"`) initialize a persistent `self._subject_index = SubjectIndex(morphology=morphology)` and `self._vnext_router = TwoStageRouter(...)` incrementally updated in `_activate`, `_remove_active`, `commit`, `_drop_owned`, `_restore`, and `load`.
- In `slot(fact)`: when `router_mode == "vnext"`, call `self._subject_index.entries_for_exact_subject(fact["subject"])` and score each candidate via `self._vnext_router.score_entry(fact["probe"], fid)` against `duplicate_theta` / `slot_theta`.
- In `write(fact)`: capture generated `rewrites_list` from `_ladder(fact)` (add `"rewrites_used": rewrites` and `"rewrites": generated` to `_ladder`'s return dict) and pass `rewrites=out["rewrites"] if (self.router_mode == "vnext" and out["rewrites_used"]) else None` to `commit()`.
- In `ask(query, history=())`: when `router_mode == "vnext"`, call `resolve_reference(query, history, self._vnext_router)` and `fid, score = self._vnext_router.route(query)` directly (no `facts` list rebuild!).
- In `_snapshot`, `_checkpoint`, `_restore`, `_activate`, `_remove_active`, `_retract_history`: include `rewrites` and resync `_subject_index` on `_restore` and `load`.
- In `_config()` and `state_hash()`: keep `"state-hash-v2"` byte-for-byte identical when `router_mode == "legacy"`; emit `"state-hash-v3"` with `verifier.config_id()`, `shortlist_k`, `morphology`, `use_rewrites_in_verifier`, and per-entry sorted `rewrites` when `router_mode == "vnext"`.
- In `save()` / `load()` / `from_file()`: write `"format": 3` with `"rewrites"` and vnext config keys when `router_mode == "vnext"`; support loading `format: 1`, `format: 2`, and `format: 3`; `from_file(path, store, scorer=None, verifier=None, shortlist_scorer=None)` reads `"config"` and constructs the right `router_mode`.

- [ ] **Step 4: Run all unit and legacy regression tests**

Run: `.venv/bin/python -m pytest tests/test_router_index.py tests/test_router_vnext.py tests/test_ledger.py tests/test_ledger_integrity.py -v`
Expected: PASS (every new test AND every existing legacy/integrity/v1-fixture test passes)

- [ ] **Step 5: Commit**

```bash
git add relic/ledger.py tests/test_router_vnext.py
git commit -m "feat(ledger): integrate Router vNext, verifier slots, rewrites and format-3 state hash"
```

---

### Task 5: Pre-Registered Routing-Only Evaluation Runner (`confirm/router_vnext_eval.py`)

**Files:**
- Create: `experiments/sandbox/live_learning/confirm/router_vnext_eval.py`
- Modify: `tests/test_router_vnext.py` (add `--smoke` unit test with mocked models/fixtures or CLI dry-check)

**Interfaces:**
- Consumes:
  - `relic.router.RouterV7`, `relic.router.TwoStageRouter`, `relic.router.RELATION_TAU`, `relic.router.make_scorer`
  - `relic.router_index.SubjectIndex`
  - `relic.verifier.LangSplitScorer`, `relic.verifier.make_verifier`
  - Existing confirm data loaders: `router_v4_calibrate.build_dev`, `router_v7_select.threshold_fpr`, `xling_route.load`, `xling_route.e3`, `xling_route.auc`, `label_sheet.routed_items`, `general_eval.prompt`
- Produces:
  - CLI: `.venv/bin/python experiments/sandbox/live_learning/confirm/router_vnext_eval.py --prereg SS164 [--arms relenc,lang_split,vnext_bge,vnext_mdeberta] [--device cuda] [--smoke] [--out PATH]`
  - Output JSON containing calibrated thresholds (`verify_tau`, `slot_theta`), CounterFact & zsRE test metrics, MMLU/ARC routed counts, BMIKE-53 Column A (EN-only store) and Column B (with `tr["subject"]` aliases), E142/E148 legit-vs-leak AUROC & operating point, E137 fresh natural near/uniform leak, `generated_keys.json` rewrite ablation, synthetic `>K` hub slice, GPU/CPU latency median + IQR, paired bootstrap 95% CIs vs `relenc`, and automated `promotion_rule` verdict per arm.

- [ ] **Step 1: Write failing test for the decision-rule evaluator and hub-slice builder**

In `tests/test_router_vnext.py`, add:
- `test_evaluate_promotion_rule_enforces_strict_author_thresholds`: import `evaluate_promotion_rule` from `router_vnext_eval` and verify:
  - passes when EN paraphrase CI lower `>= -0.01`, MMLU/ARC `== 0`, BMIKE EN question gain lower `>= +0.15`, BMIKE TR EN-only AUROC gain lower `>= +0.30` and Column-B TR recall `>= 0.75`, E142 AUROC gain lower `> 0`, E137 fresh near leak `< relenc_near`, median GPU latency `<= 30 ms`, non-routed `< 1 ms`;
  - fails if EN paraphrase CI lower is `-0.012` (fails stricter `-0.01` rule even though it would pass `-0.02`);
  - fails if MMLU/ARC routed is `1`;
  - winner selection between two passing arms picks higher near-neighbor AUROC when CIs separate, and picks faster/lighter arm when paired separation CI crosses zero.

- [ ] **Step 2: Run test to verify it fails**

Run: `.venv/bin/python -m pytest tests/test_router_vnext.py::test_evaluate_promotion_rule_enforces_strict_author_thresholds -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'router_vnext_eval'`

- [ ] **Step 3: Implement `experiments/sandbox/live_learning/confirm/router_vnext_eval.py`**

Implement cleanly following `confirm/xling_route.py` and `confirm/router_v7_select.py` conventions:
- Refuse to overwrite `--out` unless `--smoke`. Require `--prereg` unless `--smoke`.
- Pin deterministic seed (`SEED = 164`, `BOOT = 10000`, `200` on `--smoke`).
- Dev calibration on `build_dev(...)`: calibrate `verify_tau` at CF dev E3 FPR `<= 0.05` and `slot_theta` at CF dev E3 FPR `<= 0.01` (zero test leakage).
- Evaluate each requested arm across:
  1. CounterFact & zsRE main test sets (edit, paraphrase, E2, E3, synthetic distractors, zsRE loc) + MMLU/ARC 1000 (`general_eval.json`).
  2. BMIKE-53 EN & TR (1031 facts, SHA-verified): Column A (English-only store, E154-identical) and Column B (`aliases=[tr["subject"]]`), reporting subject-found count, EN/TR AUROC overall & on the 11 held-out relations, and operating-point recall/E3.
  3. E142/E148 96 labelled items (legit-vs-leak AUROC + 90%-legit-retention leak removal gap) and E137 fresh natural questions (`fresh_ladder_questions.json` near and uniform routed rates).
  4. Cached-rewrite ablation on CounterFact dev/test using `generated_keys.json` (`use_rewrites=False` vs `True`).
  5. Synthetic hub-entity slice (20 facts sharing one subject, `shortlist_k=8`) confirming top-K shortlist preserves edit recall.
  6. Latency microbenchmark (100 subject-matched queries + 100 MMLU/ARC queries, warmup 10, `torch.cuda.synchronize()` when CUDA, median & IQR in ms).
- Implement `evaluate_promotion_rule(report) -> dict` encoding the exact author-pinned criteria and tie-breaking winner selector.

- [ ] **Step 4: Run tests to verify they pass**

Run: `.venv/bin/python -m pytest tests/test_router_vnext.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add experiments/sandbox/live_learning/confirm/router_vnext_eval.py tests/test_router_vnext.py
git commit -m "feat(confirm): add routing-only pre-registration eval runner for Router vNext"
```

---

### Task 6: Pre-Registration Entry Draft & Full Verification

**Files:**
- Modify: `docs/LIVING_MODEL_CONFIRMATORY_PREREG.md` (append draft entry 164 after entry 163)

**Interfaces:**
- Consumes: `experiments/sandbox/live_learning/confirm/router_vnext_eval.py`, `docs/superpowers/specs/2026-12-04-router-vnext-design.md`
- Produces: Draft entry 164 in `docs/LIVING_MODEL_CONFIRMATORY_PREREG.md` (ready for the author to fill `TODO(author)` predictions and pin before running on GPU).

- [ ] **Step 1: Append draft entry 164 to `docs/LIVING_MODEL_CONFIRMATORY_PREREG.md`**

Follow the exact format of draft entries 160-163 in `docs/LIVING_MODEL_CONFIRMATORY_PREREG.md`:
- Title: `## 164. Router vNext: incremental morphology-aware index and multilingual cross-encoder verification (DRAFT, 2026-12-04; not pinned, not run)`
- Document exact runner command, arms (`relenc`, `lang_split`, `vnext_bge`, `vnext_mdeberta`), dev calibration rules (`verify_tau` FPR `<= 0.05`, `slot_theta` FPR `<= 0.01`), datasets (CounterFact/zsRE, MMLU/ARC 1000, BMIKE-53 Column A & B, E142/E148 96 items, E137 fresh natural questions, cached-rewrite ablation, hub slice, latency), the exact author-pinned promotion rule (strict `-0.01` EN margin, `0/1000` MMLU/ARC, BMIKE EN/TR bars, near-neighbor separation, `<= 30 ms` / `< 1 ms` latency, separation-then-speed winner rule), Phase-2 offline LoRA contingency, and `Predictions: TODO(author)`.

- [ ] **Step 2: Run full test suite and linters**

Run:
```bash
.venv/bin/python -m pytest -v
.venv/bin/ruff check relic tests experiments/sandbox/live_learning/confirm/router_vnext_eval.py
.venv/bin/black --check relic tests experiments/sandbox/live_learning/confirm/router_vnext_eval.py
```
Expected: All tests PASS, `ruff check` 0 errors, `black --check` clean.

- [ ] **Step 3: Commit**

```bash
git add docs/LIVING_MODEL_CONFIRMATORY_PREREG.md
git commit -m "docs(prereg): add draft entry 164 for Router vNext routing study"
```
