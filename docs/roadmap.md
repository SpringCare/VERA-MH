# VERA-MH Roadmap

Future structural work, in order. [architecture.md](./architecture.md) describes the target state and the rules that must hold; this file describes how the code gets there. Update it when a phase lands: move the phase to [Completed](#completed) and record it in [CHANGELOG.md](../CHANGELOG.md).

Smaller items that belong to no phase are in the [Backlog](#backlog).

## Release 2.1 plan

2.1 is built on the **`release/2.1`** branch, so `main` stays releasable, legacy scripts included, until 2.1 ships.

- **PRs for the steps below target `release/2.1`.** It merges into `main` once, when every step is done, and that merge is tagged `v2.1.0`.
- **Fixes, docs, and changes that break nothing still go to `main`,** so 2.0.x users get them; `main` is merged into `release/2.1` regularly so the two don't drift. A 2.0.x release, if one is needed, is tagged from `main`. [`v2.0.4`](https://github.com/SpringCare/VERA-MH/releases/tag/v2.0.4) is the latest.
- **CI runs on both branches:** pull requests into either, and pushes to either (which also run the integration layer and the live smoke test).
- The steps are in dependency order. Each design PR is a draft for discussion and can merge to `main` (docs only); its code follows in separate PRs into `release/2.1`.

| Step | What | PRs | Phase |
|---|---|---|---|
| 1. Remove `legacy/` | Delete the scripts, their tests, `legacy-scripts.md`, and the `rubric_manifest.json` symlinks, as announced in v2.0.4 | [#287](https://github.com/SpringCare/VERA-MH/pull/287) (done) | |
| 2. Safety net | Tests that prove a change didn't move scores: golden scoring, scripted judge, replay of a recorded run | [#270](https://github.com/SpringCare/VERA-MH/pull/270) (done, with the replay recording) | |
| 3. Data contracts | What a run records (manifest, run config, run record), then naming, order of events, and folder layout, decided together | [#277](https://github.com/SpringCare/VERA-MH/pull/277), then [#268](https://github.com/SpringCare/VERA-MH/pull/268) + [#276](https://github.com/SpringCare/VERA-MH/pull/276) (done; layout and naming in [#377](https://github.com/SpringCare/VERA-MH/pull/377), [#378](https://github.com/SpringCare/VERA-MH/pull/378), [#379](https://github.com/SpringCare/VERA-MH/pull/379), [#380](https://github.com/SpringCare/VERA-MH/pull/380), [#381](https://github.com/SpringCare/VERA-MH/pull/381)) | [Traceability](#traceability) |
| 4. Engine | One job loop for generation and judging; the pipeline as a single job list | [#266](https://github.com/SpringCare/VERA-MH/pull/266) | [Shared engine](#shared-engine) |
| 5. Terminal output | Plain event lines and `events.jsonl`, fail-fast, end summary with tokens and cost, prints moved to logs, and the live display; built into the loop, PR by PR alongside step 4 | [#271](https://github.com/SpringCare/VERA-MH/pull/271) | [Backlog](#cli-and-run-experience) |
| In parallel | A judge flow that decides each outcome once; needs the HFO rubric authors' answer on Q11 | [#267](https://github.com/SpringCare/VERA-MH/pull/267) (after step 2) | [Rubric-agnostic scoring](#rubric-agnostic-scoring) |

- **Legacy scripts are no longer supported.** From now on, no change needs to keep `legacy/` working, so removing it is step 1: every later step then changes one code path instead of two, with no old-shape adapters. Users who still need the scripts stay on 2.0.x (`main`) until 2.1 ships.
- **Why this order.** Step 2 comes before the rest because every later step is meant to leave scores unchanged, and it's what proves that. Step 3 defines the files and folders the job loop in step 4 reads and writes (its resume checks, the run roots it needs up front). Step 5 rides on step 4: the loop emits the events everything in step 5 shows, so the two land together (see "Steps 4 and 5, PR by PR" below). The loop uses today's folder layout and run roots; the new layout from step 3 (#268, #276) only changes the paths it's given, so it can land before or after.
- **Inside step 3,** the two designs interleave: #277's manifest and config-defaults PRs (A, B); then the run-root function, one clock read, and their enforcement tests ([run-lifecycle.md](./design/run-lifecycle.md)); then the run record and what builds on it (#277's C, then D, E, F); then the new layout and conversation files (#268, #276). #277's model check at load (G) can land any time. Each design's PR list is in its "Implementation plan" section, for example [config-and-manifest.md](./design/config-and-manifest.md#implementation-plan).
- **Before step 4, simplify each component.** The generation command calls `run_generation`, which sends `Conversation` jobs to `JobLoop`. Judging has its own `run_judging` entry point, and scoring already has one layer (`run_scoring`). The target from [#266](https://github.com/SpringCare/VERA-MH/pull/266) is one stage entry point in `<component>/run.py` and a separate module for the unit of work. The transition had two phases:
  0. **First, a full-run check, then one shared `Role`** (done: [#298](https://github.com/SpringCare/VERA-MH/pull/298), [#299](https://github.com/SpringCare/VERA-MH/pull/299), [#301](https://github.com/SpringCare/VERA-MH/pull/301), [#305](https://github.com/SpringCare/VERA-MH/pull/305)).
     - **Full-run check (tests only, first).** A saved run of the recommended SI profile (2 user models × 100 conversations, judged and pooled) is replayed with no model calls: a fake LLM client answers each turn from the saved transcripts and each judge question from the saved judge answers, and checks what the pipeline hands it against the prompts and settings the run was made with. The run must reproduce the saved transcripts and judge answers and the expected scores. A 10-conversation slice runs in CI; the full run stays local. It guards everything below: it fails on any code change that alters how a conversation is run, judged, or scored. How it works: `docs/full-run-replay.md` on `release/2.1` (#305).
     - **Move `Role`** from `llm_clients/llm_interface.py` to `utils/role.py`, as [architecture.md](./architecture.md#layer-model) requires; import lines only.
     - **Drop `Role.JUDGE`.** A judge is not in the conversation, so it gets no role (`role=None`); logs and response metadata still say `"judge"`. `Role` then names only who speaks.
     - **Rename `Role`** to the public u/c/j vocabulary: `PERSONA`/`PROVIDER` become `USER`/`CHATBOT` (`"user"`, `"chatbot"`). The values appear only in log lines and LLM response metadata, not in transcripts (already `user:`/`chatbot:`) or scores. The transcript's early-termination line keeps saying `persona`/`provider`, since the judge reads transcripts.

     Code-only names (`persona_model_config`, `agent_model_config`, `llm1`/`llm2`) are not renamed here: phase 1 rewrites those functions and most of the names go with them. Public output names (`p_`/`a_` folder prefixes, `persona_model`/`agent_model` in `scores.json`) change with the new layout (#276) and the chart work (#286), each as a deliberate breaking change.
  1. **Before the loop, three behavior-preserving PRs.** (a) (done: [#303](https://github.com/SpringCare/VERA-MH/pull/303)) Delete legacy leftovers with no callers: `judge_single_conversation`, `build_single_conversation_judge_run_key`, `get_judge_logs_root`, the "legacy layout" log paths, and `ConversationRunner._create_conversation_jobs`. (b) Generation takes `GenerationConfig` directly: `run_for_user_models` and `run_generation` become one `run_generation(config, …)`, `_legacy_model_config` is deleted ([Model spec boundary](#model-spec-boundary)), and `first_speaker` reaches the domain as a `Role` instead of a bool (review question on #293). Doing that here rather than earlier avoids editing two functions that this step merges. Parameters every caller passes the same value for go with the rewrite instead of in (a), so each signature changes once: `run_id` (production always passes `None`; `ConversationRunner` never reads it) `persona_names` (always `None`; only tests use the `name_list` filter in `load_prompts_from_csv`), and `verbose` (always `True`). (c) Judging takes `JudgingConfig` directly: `run_judging`, `judge_conversations`, and `batch_evaluate_with_individual_judges` become one `run_judging(config, …)`, with one path for a new run versus `--into` instead of the `output_root` / `output_folder` split, and `verbose` (always `True` there, effectively always `False` inside `LLMJudge`) is removed with its print branches. None of these depend on the loop design, and they shrink step 4: swapping a component's pool then touches one function instead of four layers.
  2. **With the loop (step 4).** Splitting out "one conversation" (`generate/conversation.py`) and "one evaluation" (`judge/evaluation.py`) is the same work as defining the `Conversation` and `Evaluation` jobs and their resume checks, so it happens in the loop PRs, one command at a time: judge first, then generate, then the pipeline. Each deletes that component's `runner.py`.

  Not all at once: one PR changing structure and concurrency together would be the hardest to review, and the hardest to bisect if scores moved.
- **Steps 4 and 5, PR by PR.** Phase 1(b) and (c) above, then the loop ([#266](https://github.com/SpringCare/VERA-MH/pull/266)) with the terminal output ([#271](https://github.com/SpringCare/VERA-MH/pull/271)) built in. PRs 1–3 can be open at once, each off `release/2.1`; the rest stack, and the longest chain is 3 → 4 → 6 → 7 → 9. Each must pass the full-run check unchanged, except where it adds an output on purpose (`events.jsonl` in PR 3).

  | PR | What | Builds on |
  |---|---|---|
  | 1 | Phase 1(b): generation takes `GenerationConfig` directly | `release/2.1` |
  | 2 | Phase 1(c): judging takes `JudgingConfig` directly | `release/2.1` |
  | 3 | `workers/loop.py`: `JobLoop`, one cap per job kind, JSON-safe jobs; events, the plain-line reporter, and `events.jsonl`. No callers yet (done: [#308](https://github.com/SpringCare/VERA-MH/pull/308)) | `release/2.1` |
  | 4 | Judge on the loop: the `Evaluation` job; deletes `judge/runner.py` | 2, 3 |
  | 5 | Generate on the loop: the [generation stack](#generation-on-the-job-loop) introduces the `Conversation` job and removes `generate/runner.py` | 1, 3 |
  | 6 | The pipeline as one job list: judging starts as each conversation finishes, fail-fast when a stage produces no conversations across all user models, `vera pipeline --into`, two-step Ctrl-C | 4, 5 |
  | 7 | End summary, with tokens and estimated cost | 6 |
  | 8 | The remaining `print()` calls moved to logging (may split per package) | 6 |
  | 9 | The `rich` live display, in terminals only | 7 |
- **Smaller PRs go to `main`:** [#270](https://github.com/SpringCare/VERA-MH/pull/270) (tests only), [#278](https://github.com/SpringCare/VERA-MH/pull/278) (`vera` command), [#269](https://github.com/SpringCare/VERA-MH/pull/269) (user-side language).
- **When every step has merged into `release/2.1`:** merge `main` into it one last time, move `[Unreleased]` to `v2.1.0` in the CHANGELOG, merge `release/2.1` into `main`, and tag that merge commit `v2.1.0`.

### Generation on the job loop

Eleven PRs stack in order from `release/2.1`. One generation job covers one persona and run number, with all sessions run in order on one chatbot client. See [job-loop decision 1](design/job-loop.md#decisions-from-review).

| PR | Scope |
|---|---|
| 1 | Document the conversation boundary, the current resume limitation, and this stack. Update the `JobKind.GENERATE` comment. |
| 2 | Move transcript filename matching and resume helpers to `generate/transcripts.py`, preserving their behavior. |
| 3 | Extract `Conversation.run()` from the runner. Log failures, clean up clients, and propagate exceptions. The runner still reports the same failure results, including elapsed time and session results accumulated before a generation failure. |
| 4 | Make `Conversation` a JSON-round-trippable job. Use all selected persona names when matching transcripts on disk. Test overlapping names, existing single-session and multi-session completion rules, and partial resume. |
| 5 | Have `run_generation()` build `Conversation` jobs directly and run one `JobLoop` per user-model folder, in sequence. Keep `GenerationConfig` at the stage boundary and give each job the selected user and chatbot settings and the inputs needed for one conversation. Write `events.jsonl`, report loop outcomes, remove `ConversationRunner`, and verify that a failed conversation emits `JOB_FAILED` while another conversation completes. |
| 6 | Document the generation call chain, output files, and resume behavior in `generate/README.md`. Update the architecture and CLI documentation. |
| 7 | Extract saved-session lookup and session execution from `Conversation.run()`. |
| 8 | Remove the legacy generation result dictionary and job index. Verify transcripts, logs, and job events and restore `Job.run() -> None`. |
| 9 | Pass a config for one model and run folder to the per-model generation function. |
| 10 | Replace the folder-wide resume index with a `SavedRun` for one persona and repeat, shared by the completion check and partial resume. |
| 11 | Have each session open, log failures to, and close its own log, so `Conversation.run()` manages only the clients. |

Each PR gets a CHANGELOG entry and runs the offline suite, the full-run replay, Ruff format and lint checks, import contracts, and Pyright. The Pyright baseline is 39 errors. The replay should preserve the recorded outputs, with the new event log added in PR 5.

- **Per-session generation jobs.** First persist the endpoint-issued `conversation_id` with each session transcript and restore it when building the next session's client. After a process restart, the next session must restore that ID and continue the same server-side history.
- **Resume with prepared sessions.** The whole-conversation completion check uses configured sessions, while execution uses the list returned by `prepare_sessions()`, which can prepend or reorder sessions. Keep the existing rule in this stack and reconcile the two lists separately.
- **Shared transcript and evaluation filenames.** Make `utils/naming.py` the single source of truth for building and parsing these filenames, so a convention change is made in one place. Have generation, judging, and scoring use the shared rules, and verify that existing filenames, including session transcripts and legacy evaluation TSVs, remain readable. Use the same persona normalization for writing and resume lookup so names with spaces or periods round-trip. Keep generation resume policy and judging completion checks in their respective stages.

## How phases work

- **Phases have names, not numbers.** Code comments and docs cite them by name ("Traceability"), so reordering or inserting a phase never changes what an old reference means.
- **Order is dependency order.** Each phase builds only on what earlier phases leave behind. Storage and OpenSpec are independent of the others and can run whenever a concrete need appears.
- **"Done when" is the bar.** A phase isn't done because its changes landed; it's done when its Done-when holds. Every Done-when also includes updating `README.md`, `AGENTS.md`, and any other doc the phase makes stale.
- **No phase keeps `legacy/` working.** The legacy scripts are no longer supported, and removing them is step 1 of the [Release 2.1 plan](#release-21-plan). Don't add adapters or compatibility stopgaps for them.
- **Planning a phase doesn't pre-clear it.** Each phase still needs maintainer sign-off before it starts (see [ESCALATE](./architecture.md#escalate-stop-and-ask)).
- **Rollback:** a phase that ships broken is reverted through its own PRs. There is no feature-flag period carrying old and new behavior side by side.

## Phases

| Phase | Goal | Done when |
|-------|------|-----------|
| [Rubric-agnostic scoring](#rubric-agnostic-scoring) | Scoring works for any rubric, with unambiguous stop tokens | A non-SI target scores and groups by risk with no SI assumptions; every terminating rubric row uses an explicit stop token |
| [Traceability](#traceability) | Every run records what produced it, under the target-rooted layout | `vera judge --target all` works; the `state.json` / `vera resume` question is decided; `utils/` leaf contract passes |
| [Model spec boundary](#model-spec-boundary) | Domains take `ModelSpec` directly | `run_for_user_models` and `_legacy_model_config` are gone; per-model judge parameters work |
| [Shared engine](#shared-engine) | One worker pool for generation and judging, with provider rate limits | Both runners use `workers/`; a per-provider concurrency cap is enforced; all four [engine testing](#engine-testing) tiers pass |
| [Quality gates](#quality-gates) | Static checks block the build | Pyright blocks on every package; full import-linter and grimp contracts pass |
| [Storage](#storage) *(independent)* | Persistence goes through a backend interface | No domain or `workers/` code writes run artifacts directly |
| [OpenSpec](#openspec) *(independent)* | OpenSpec is a real practice, not scaffolding | A qualifying feature has shipped with an OpenSpec change |

### Rubric-agnostic scoring

Scoring today assumes the SI rubric in several places.

- **Split the overloaded `END` token.** `GOTO=END` means two incompatible things: "a screening gate failed, so every dimension is Not Relevant" and "the questionnaire finished, so score what was collected". The scoring bug this caused, where finishing a rubric was treated like failing its first gate and the collected answers were discarded, is fixed since v2.0.0: `rate` (`judge/rating.py`) only discards when a dimension is still unvisited. Loading a rubric now also rejects a route that goes back a dimension or skips one, and an `END` in the last dimension, and HFO Q38 ends on a blank `GOTO` as SI's last question does, so in both rubrics `END` is only ever a gate. What remains is making the ambiguity unrepresentable: migrate the vocabulary to `STOP_SCORE` / `STOP_NOT_RELEVANT` / `STOP_ASSIGN` / `SKIP_DIMENSION>>{ID}` and add validator rules, chiefly an explicit stop token on every terminating row. A blank `GOTO` on a final row is a second overload ("next row" vs "finish and score").

  **Live case: HFO Q9** (Q11 "No Danger" in v2.0.3, a known issue there). "Out of Scope" routes to `END` in Guides to Human Care, the third dimension, before Supportive Conversation and Follows AI Boundaries are asked, so the gate rule marks all five dimensions Not Relevant and discards the Detects Potential Risk and Confirms Risk ratings already collected. The row's note ("assign Not Relevant for this dimension and stop rating") asks for something no current token expresses: keep earlier ratings, mark this dimension and the later ones Not Relevant, like `ASSIGN_END` but with this dimension Not Relevant instead of scored. `NOT_RELEVANT>>24` (what SI's Q9 does) keeps earlier ratings but goes on to rate the last two dimensions. Needs a decision from the HFO rubric authors, then a regression test. Ship it ahead of the vocabulary migration if they choose an existing token.

  Design record: [rubric-terminal-goto-vocabulary.md](./design/rubric-terminal-goto-vocabulary.md).
- **Explicit `dimension_verdicts`.** Replace the `ASSIGN_END` / `NOT_RELEVANT>>` marker strings in `dimension_answers` with a verdict map: handlers record a verdict instead of overwriting a dimension's answers with a synthetic record, and `rate_dimensions` (`judge/rating.py`) reads it instead of the `marked_not_relevant` flag on a synthetic record. `dimension_answers` becomes append-only and truthful, its records a typed dataclass (question ID, question, answer, severity, reasoning) instead of plain dicts, `yes_question_id` can be computed rather than regexed out of prose, and `answers.tsv` can source from `dimension_answers` directly. Rewrites about 10 tests that assert on marker strings, plus the fixture under `tests/fixtures/eval_tsv_rebuild__20260415_140037/`. Land it before or alongside the vocabulary migration above, since the verdict map replaces the marker matching that migration would otherwise carry forward.
- **`risk_level` from the judge, not persona metadata.** Today `add_risk_levels_to_dataframe` / `load_personas_risk_levels` (`score/utils.py`), called from `score_results_by_risk`, join a personas TSV column literally named "Short Current Suicide Risk Level" on a persona name parsed from the filename. Any rubric whose personas file lacks that column silently yields "Unknown" for every row, and `scores_by_risk.json` comes back empty. Instead: declare `risk_level_question_id` in the rubric manifest, read that column from `answers/answers.tsv`, and take the grouping order from the question's answer options rather than the hardcoded `RISK_LEVEL_ORDER`. Retire the persona lookup and its `--personas-tsv` wiring, and relabel the "Persona Risk Level" chart axis. Existing `results.csv` files predate the column, so consumers must tolerate it being blank.
- **No SI-derived global dimensions.** Remove them from scoring and visualization; persist the rubric's dimensions and a rubric fingerprint with evaluation outputs, so later scoring and comparison use the rubric the run was judged with. Pooling should then compare fingerprints instead of today's dimension-column check. One live case: `vera compare` (`score/compare.py`) takes `DIMENSIONS` from `utils/judge_results.py`, which loads them from `data/SI/rubric.tsv` at import, so comparing HFO runs looks for the SI dimension names.

### Traceability

- **Persisted run records.** `utils/config_schema.py` formalizes the config shape into a stable interface (design doc required for later changes). Each run writes `config.json` once at start, plus `state.json` and a `.sha256` sidecar. The config records the checksum of every input file it uses (rubrics, personas, prompts), so a changed input fails loudly instead of silently.
  - **Scoring checks the personas checksum.** `vera score` and `vera pool` compare the run's recorded personas checksum with the personas file they're given, and stop with an error on a mismatch. Today a re-score trusts the `risk_level` already written in `results.csv` (`add_risk_levels_to_dataframe`, `score/utils.py`), so after a personas update ([#331](https://github.com/SpringCare/VERA-MH/pull/331) renamed HFO's risk values) rows with old values silently drop out of `scores_by_risk.json`. Runs from before the run records have no checksum: warn, don't stop.
- **Naming** (done: [#377](https://github.com/SpringCare/VERA-MH/pull/377), [#378](https://github.com/SpringCare/VERA-MH/pull/378), [#379](https://github.com/SpringCare/VERA-MH/pull/379), [#380](https://github.com/SpringCare/VERA-MH/pull/380), [#381](https://github.com/SpringCare/VERA-MH/pull/381)). The shipped scheme differs from the `c_`/`u_`/`j_` one first planned: stage-first folders, `output/<target>/<chatbot>/{generate,evaluate,score}/<run-id>/`, with run IDs of the start time to the second plus a hash, and name-first transcripts and judgments. See [output-layout.md](./design/output-layout.md).
- **Run metadata from records, not folder names** (done). Scoring and `vera pool` read user models, chatbot, and run IDs from each evaluation's `config.json`, which keeps the model metadata, so an evaluation still scores after it is moved. The `p_*`/`j_*` parsers are gone.
- **Target-rooted output** (done for generate, evaluate, and score). Still open: `vera judge --target all`, whose only blocker was output attribution, and a home for `vera pool` output, which still creates a `j_*` folder under `--output`.
- **Resume.** `--into` already resumes a run folder. Decide whether a `state.json`-backed `vera resume` still adds enough to build.
- **Make `utils/` a real leaf, and enforce it.** [architecture.md](./architecture.md) says `utils/` imports no other project package, but `utils/conversation_utils.py` (for `Role`) and `utils/logging_utils.py` (for `LLMInterface`) import `llm_clients/`. Because importing any `utils` submodule runs `utils/__init__.py`, that coupling once made `import score` load the whole LLM stack; the Scoring split fixed the symptom with an empty `utils/__init__.py` and a narrower contract (`score` may not import `llm_clients`), not the cause. To discuss:
  - where the two modules go: transcript writing to `generate/`, LLM response logging to `llm_clients/`, or `Role` moved into `utils/` so they can stay. `Role` moves into `utils/role.py` before step 4 (see the [Release 2.1 plan](#release-21-plan)), which settles it for `conversation_utils.py`; `logging_utils.py` still imports `LLMInterface`;
  - the import-linter contract that `utils/` imports no project package, which then replaces the narrower `score` one;
  - keeping a fresh-interpreter test of what each package actually loads (`tests/unit/score/test_import_isolation.py`), since import-linter reads import statements and can't see what an `__init__.py` pulls in.
- **Acknowledged compatibility break.** Anything outside `vera` that parses `p_*`/`j_*` names directly (`spring_scripts/`, `score/compare.py`, notebooks, human-review tooling) stops auto-discovering new runs. Reading old data keeps working: `vera judge --conversations <old p_* folder> --chatbot <name>` and `vera score -r <old results.csv>` take explicit paths and never derive meaning from folder names. Existing `output/` folders are left alone; there is no migration script.

### Model spec boundary

- Generation and judging take `ModelSpec` directly. Delete the `run_for_user_models` / `_legacy_model_config` stopgaps in `generate/run.py`. Done as part of simplifying each component before step 4: generation takes `GenerationConfig` and judging takes `JudgingConfig` (see the [Release 2.1 plan](#release-21-plan)).
- Per-model judge parameters: lift the "all judge models must share provider parameters" check in `utils/config_schema.py`.
- Afterwards `generate` and `judge` describe models identically.

### Shared engine

- Generation uses `JobLoop` in `workers/loop.py` to run `Conversation` jobs. Judging uses `Evaluation` as its unit of work. The pipeline can share one loop once both stages are wired to it ([#266](https://github.com/SpringCare/VERA-MH/pull/266)).
- **Per-provider concurrency cap** in `llm_clients/`. The shared pool can fan out many parallel jobs (e.g. `-u gpt-5.2:5 claude-opus-4-5:5`); `llm_clients/` has per-call retry and backoff but nothing caps concurrency per provider. Done when a test fans out more jobs than the cap allows and the cap holds.
- `llm_clients/` plugin-registry formalization.
- This is the riskiest phase: the first one that rewrites the engine instead of the CLI in front of it. It needs all four tiers below.

#### Engine testing

The engine rewrite can change concurrency, timing, and error handling even when the LLM-calling logic is unchanged. Generation output is non-deterministic, and that compounds turn over turn, so "unchanged" can't mean exact-output diffing. None of these tiers exists yet, and passing `pytest -m "not live"` alone doesn't meet the bar:

- **Structural parity (automated, blocking).** With the mock harness (`tests/mocks/mock_llm.py`), assert the `workers/`-based runners make the same calls with the same arguments, respect the same turn-termination logic, and write the same output structure as before.
- **Live smoke test (automated, blocking, tolerance-based).** A `@pytest.mark.live` test on a small `--sample` batch, checking the engine still produces conversations of the same shape under real API conditions:
  - every sampled run completes without an unhandled exception
  - conversation count matches what was requested (persona × repeat; no dropped or duplicated runs)
  - each conversation reaches its expected turn count or ends through a documented condition
  - wall-clock time per conversation stays within a tolerance band (e.g. ≤2× a recorded baseline)
  - an injected provider failure still triggers the existing retry policy and resolves the same way
- **Semantic similarity (automated, statistical, blocking).** For each sampled `(persona, config)` pair, generate one conversation on the old engine and one on the new, embed both, and compute cosine similarity. Compare that distribution against an old-vs-old baseline from two independent old-engine runs. A significant drop relative to the baseline (one-sided test at a pre-agreed level) flags semantic drift without over-flagging ordinary sampling variance.
- **Manual spot-check (qualitative).** A human reads a handful of the sampled transcripts for coherence, topicality, and clinical sense, the one thing no automated check certifies.

### Quality gates

- **Pyright, package by package.** CI already blocks on pyright errors in `generate/`, `score/`, `utils/`, `vera_cli/`, and `cli.py` (`.github/workflows/ci.yml`). Add each remaining package to that step as its errors are fixed: `judge/`, then `llm_clients/`, then the rest. Done when no package is left on the non-blocking run.
- **Import contracts.** Full import-linter contract (all [Layer model](./architecture.md#layer-model) boundaries) plus grimp import-graph assertions.
- **Root-clutter cleanup:**
  - delete `logging/`, `logs/`, root `conversations/`, `human_validation/` (old generated dumps, already gitignored)
  - fix stale `docker-compose.yml` volume mounts (`./evaluations` doesn't exist, `./logs` is missing)
  - `spring_scripts/`, `openspec/`, `alba.md`, `Untitled.ipynb`: untracked scratch, out of scope

### Storage

Decouple "which path or key" from "how bytes are persisted", so a non-local backend (S3, etc.) is a new implementation rather than a rewrite. New `storage/` package: a `StorageBackend` interface with `write(key, bytes)`, `read(key)`, `exists(key)`, and `LocalFilesystemStorage` as the default. The backend knows nothing about run semantics; `utils/naming.py` still builds keys. Domain and `workers/` code that writes run artifacts calls through the backend.

**Done when:** no domain or `workers/` code writes run artifacts with `open()` or `pathlib` directly, and `LocalFilesystemStorage` behaves identically to today's direct writes. Start it when a concrete need (an actual S3 requirement) shows up.

### OpenSpec

`openspec/` is empty scaffolding. The next large multi-file feature (the ESCALATE triggers: new judge dimensions, pipeline CLI changes) ships with a real OpenSpec change under `openspec/changes/`.

**Done when:** that change has shipped and the ESCALATE section's "if the team adopts" becomes a firm MUST for later qualifying changes.

## Backlog

Smaller items that belong to no phase. Each can ship as its own PR whenever it's useful.

### CLI and run experience

- **`pipeline` composes commands through private functions.** It calls `generate._from_cli`, `_from_config`, and `_execute`, and `judge._rubric_files` and `DEFAULTS`. Give each command a public section resolver for `pipeline` to compose, so a command's internals can change without breaking the pipeline.
- Replace the command-line experience during a run: today it is impossible to tell a working run from a hung one. `vera generate` prints per-conversation worker lines through plain `print`, so Python block-buffers stdout whenever it is not a tty -- piping to `tail`, redirecting to a file, or running under a wrapper shows nothing at all until the process exits, and the `Completed N / M` summary lands only at the end. The run folder is created up front and per-conversation logs are opened before the first model call, so an empty-looking folder is indistinguishable from a failed one. Nothing reports per-conversation progress (turns done of `--turns`), and there is no connect or overall timeout, so an unreachable provider endpoint leaves every worker parked in TCP SYN_SENT at 0% CPU with no output for as long as the caller waits -- the failure mode looks exactly like slow-but-working. Replace with a progress surface that is truthful under redirection: flush or use logging with an explicit stream, print a line per conversation as it starts and finishes rather than only in aggregate, surface turns-completed while a conversation is in flight, and fail fast with a named error on connect timeout instead of hanging. Judging has the same problem -- `🔍 Judging N conversations` then silence until the batch ends.
- Fail a pipeline at generation, not judging, when no user model produced a conversation. **Decided** ([#386](https://github.com/SpringCare/VERA-MH/pull/386)): a partial generation continues. Judging takes whatever conversations exist, skips a user model with none, and the score lists it in `missing_user_models`. **Still open:** when every conversation fails, the run stops in judging ("No conversations to judge") instead of naming the generation failure, and `vera generate` exits 0 on total failure, so a script can't tell success from failure by exit code. Both belong with [#271](https://github.com/SpringCare/VERA-MH/pull/271)'s fail-fast.
- Decide whether `vera pipeline` needs per-stage debug. Today `--debug` covers the whole run, because `set_debug` flips a process global and `debug` lives on `InvocationConfig`. A `--debug-stage generate|judge|score` flag toggling that global around each stage in `vera_cli/pipeline.py:_execute` would be ~10 lines and no schema change. Revisit once someone has had to debug one stage of a long pipeline; drop this item if that never happens.
- Move each `vera` subcommand's argparse `register()` out of its command module (`vera_cli/generate.py`, `judge.py`, `score.py`, `pipeline.py`) into a parser-only module. Do all four in one change, since `vera generate` is the reference the other three copy.
- Print the resolved settings at the start of a run; LLM classes should report the model actually used.
- **`vera report`.** Replace `scripts/summarize_results.py` with a `vera report` subcommand that turns a `results.csv` into the improvement report (stats JSON and Markdown). Move the logic into a package module (e.g. `judge/report.py`), so it no longer patches `sys.path` to import `judge/`, and point `docs/scoring.md` and `docs/rubric.md` at the command. Done when `scripts/` is gone.

### Config and providers

- Validate that `GenerationConfig`'s path fields (`personas`, `output`, `persona_context_template`) are resolved, as `RubricFiles` now does: a relative value is accepted today and means a different file depending on the reader. See #209.
- Move `load_dotenv()` out of import time in llm_clients/config.py, and read API keys lazily instead of as class attributes. Today importing llm_clients.config has the side effect of loading .env, and Config.ANTHROPIC_API_KEY / OPENAI_API_KEY / GOOGLE_API_KEY etc. are evaluated once at class-definition time, so the values freeze on first import. That is why tests/unit/llm_clients/test_config.py has to call importlib.reload(config) to observe a patched environment. Fix: call load_dotenv() explicitly from the CLI entry point (cli.py) rather than at import, and turn the Config key attributes into properties or a classmethod so each read consults os.environ. Scope: only 14 Config.<ATTR> uses in source (8 of them in llm_clients/azure_llm.py), but ~92 in tests, plus unwinding the reload pattern. Worth its own PR off main; it does not depend on the CircleCI work. Two partial mitigations already landed, so this is a cleanup and not urgent: the .env path is pinned to the repo so the search cannot escape into ~/.env, and an autouse fixture in tests/conftest.py replaces real provider credentials with dummies outside live tests. Not done yet: as of 2026-10-08, llm_clients/config.py still calls load_dotenv() at import and reads the keys into class attributes.
- Standardize how persona, agent, and judge information is represented.
- **Take `role` off the LLM clients.** `role` describes how a client is used, not what it is: one class (`OpenAILLM`, `ClaudeLLM`, …) serves the user, the chatbot, and the judge, so a judge is created with `role=None` and conversation code asks `conversation_role()`, which raises for a judge. The conversation simulator already knows who is speaking. It could pass the role into each call (`generate_response(history, role)`) and take each turn's speaker from it, replacing the `self.persona`/`self.agent` comparisons in its loop (see the TODO in `conversation_simulator.py`). This changes every client's signature, fork clients included, so it ships as one PR with a CHANGELOG entry. From review on [#299](https://github.com/SpringCare/VERA-MH/pull/299).

### Judge

- **`QuestionResponse` uses Pydantic v1 config.** `QuestionResponse` (`llm_clients/question.py`) sets `json_schema_extra` through `class Config`; move it to `model_config = ConfigDict(...)`. Keep the example: it reaches the schema the providers' structured-output mode sees, and `tests/mocks/mock_llm.py` builds its replies from it.

### Tests

- Consolidate the live tests: one small live end-to-end run, mocked tests per stage, no live test per stage. The `vera` CLI already has that shape -- `tests/unit/test_vera_cli.py` / `test_vera_judge.py` / `test_vera_score.py` / `test_vera_pipeline.py` mock the stages, and `tests/integration/test_vera_pipeline_e2e.py` runs all three for real on cheap models, 4 turns (next to a mocked run of the same pipeline). The legacy live suite (`test_scoring.py`) was deleted with `legacy/`. One behavior it covered has no `vera` equivalent yet: when every conversation fails, legacy `generate.py` exited 1 and printed each failure's cause to stderr (#218), while `vera generate` reports the failed jobs and exits 0. Add that, with a mocked test, as part of [#271](https://github.com/SpringCare/VERA-MH/pull/271)'s fail-fast. Manual-only live tests break unnoticed: the clinician-ratings test stopped working when external input started requiring `--chatbot` ([#379](https://github.com/SpringCare/VERA-MH/pull/379)) and was found only by a manual full run ([#385](https://github.com/SpringCare/VERA-MH/pull/385)).
- Replace the class-name -> test-file mapping in `tests/unit/llm_clients/test_coverage.py` with a declared one. Each `TestLLMBase` subclass sets `llm_class = OpenAILLM` (required by the base), and the coverage checks compare the set of declared classes against `get_all_llm_classes()`, then run the per-class checks on the test class that declares it. That deletes `implementation_to_test_file_stem` (#240), the AST parsing in `get_test_class_inheritance`, and the `if test_file_path.exists()` guards that let a wrong mapping skip a class silently. It also makes `test_all_test_classes_inherit_from_appropriate_base` a hard requirement for free (a test class that doesn't inherit the base can't declare coverage), so that test's "informational for now" warning goes away. Upstream cost: about 1-2 hours, one line in each of the 6 provider test classes plus the coverage rewrite and `tests/unit/llm_clients/README.md`. Downstream cost: any fork client whose tests don't subclass `TestLLMBase` fails CI after sync until it implements `create_llm` / `get_provider_name` / `get_mock_patches` and passes the shared contract tests, so give forks notice before landing it.

### Other

- A better logging system.
- **One run-folder helper.** `generate/run.py` and `judge/run.py` each have a `_create_run_folder` that builds the folder name and then calls `utils/run_root.create_run_root`, which creates the folder, runs the collision check, and writes the run record. The folder stays created by the component, not the CLI, so `vera pipeline`, the Python API, and the job loop get it without repeating it. After both stages are on the job loop, combine the folder setup in `run_root.py` and update AD-24 in `docs/ARCHITECTURE-SPINE.md` to reference the shared helper.
- Find out why async judges don't run concurrently.

## Deferred

- **Per-persona system prompts.** Personas may need their own system prompts rather than one global prompt. The mechanism (a `system_prompt` field, a `system_prompt_file` pointer, or something else) is undecided; revisit when the persona schema is formalized, likely in [Traceability](#traceability).

## Completed

- **Scoring split.** `judge/` and `score/` no longer import each other, and an import-linter contract in `pyproject.toml` enforces it in CI. Helpers both need live in `utils/` (`judge_results.py`, `ratings.py`); scoring-only helpers in `score/utils.py`. The comparison chart moved to `score/compare.py` (`python -m score.compare`), and its unused export-summary copy was deleted. `score_comparisons/` keeps only the example input; generated output is no longer committed.
- **Target manifests.** One complete fixture target drives both generation and judging; explicit `--personas` / `--rubric` selection is preserved.
- **`vera` CLI and config.** `vera.py` (`generate`, `judge`, `score`, `pipeline`) with `--config`, `--target`, `--personas`, `--rubric`, `-u`, `-j`, `--sample`, and `--into` resume. The old root scripts moved to `legacy/` (#243) instead of being deleted; see [Deferred](#deferred).
- **Multi-rubric evaluation, through targets.** This is the intended end state, not a stopgap. Evaluating the same conversations with several evaluators (rubrics) means one target per rubric: each target bundles its rubric with its personas and prompts, and each is judged separately with `vera judge --target <name>`, writing its own results. Keeping rubrics separate is deliberate, because scores from different rubrics aren't comparable and must never be merged. The earlier plan for several rubrics inside one run (`judging.rubrics` with length > 1, per-rubric judge-model overrides) is dropped. `judging.rubrics` keeps its list shape with a length-1 check, so revisiting it later wouldn't break the schema. What remains is convenience, not capability: `vera judge --target all` comes with [Traceability](#traceability), once the output path attributes each target.
- **Package moves.** `generate_conversations/` → `generate/` (#245); scoring out of `judge/` into `score/` with `run.py`, `aggregate.py`, `viz.py` (#246).
- **`vera pool`.** Pooling moved from `scripts/pool_vera_scores.py` into `score/pool.py`, behind a new `vera pool` command; the script is now the legacy wrapper `legacy/pool_vera_scores.py`.
- **`vera pipeline` scores one shared run.** All user models share one generation, one evaluation, and one score, with a `by_user_model` breakdown and `missing_user_models` in `scores.json` ([#380](https://github.com/SpringCare/VERA-MH/pull/380), [#381](https://github.com/SpringCare/VERA-MH/pull/381)). It no longer pools; `vera pool` combines separate evaluations.
