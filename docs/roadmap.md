# VERA-MH Roadmap

What's left to build, most urgent first. [architecture.md](./architecture.md) describes the target state and the rules that must hold; this file lists the work still between the code and that state. When an item lands, move it to [Completed](#completed) as one line with its PRs, and record it in [CHANGELOG.md](../CHANGELOG.md). The reasoning lives in the PRs and design docs, not here.

## Release 2.1 plan

2.1 is built on the **`release/2.1`** branch, so `main` stays releasable until 2.1 ships.

- PRs for the items below target `release/2.1`. Fixes, docs, and changes that break nothing go to `main`, so 2.0.x users get them, and `main` is merged into `release/2.1` regularly. [`v2.0.4`](https://github.com/SpringCare/VERA-MH/releases/tag/v2.0.4) is the latest 2.0.x release.
- CI runs on pull requests into, and pushes to, both branches.
- Legacy scripts are not supported: no change needs to keep them working, and no adapter for them is added.

Generation and judging already run on the job loop. What remains is the rest of the loop and terminal-output plan ([#266](https://github.com/SpringCare/VERA-MH/pull/266), [#271](https://github.com/SpringCare/VERA-MH/pull/271)), in this order:

| Item | What | Builds on |
|---|---|---|
| Pipeline as one job list | Judging starts as each conversation finishes; `vera pipeline --into`; two-step Ctrl-C. Fail at generation, naming the failure, when no user model produced a conversation, and make `vera generate` exit non-zero when every conversation fails. A partial generation keeps going: judging takes whatever exists and the score lists empty user models in `missing_user_models` ([#386](https://github.com/SpringCare/VERA-MH/pull/386)). | — |
| End summary | Tokens and estimated cost at the end of a run | Pipeline as one job list |
| Logging | The remaining `print()` calls move to logging (may split per package) | Pipeline as one job list |
| Live display | The `rich` live display, in terminals only | End summary |
| Judge flow *(in parallel)* | A judge flow that decides each outcome once ([#267](https://github.com/SpringCare/VERA-MH/pull/267), design draft) | — |

Each must pass the full-run replay unchanged, except where it adds an output on purpose.

**When every item has merged:** merge `main` into `release/2.1` one last time, move `[Unreleased]` to `v2.1.0` in the CHANGELOG, merge `release/2.1` into `main`, and tag that merge commit `v2.1.0`.

## After 2.1

Larger work, grouped into phases. Phases have names, not numbers, so docs can cite them without breaking when the order changes. A phase is done when its "Done when" holds, including updates to `README.md`, `AGENTS.md`, and any doc it makes stale. Each phase needs maintainer sign-off before it starts (see [ESCALATE](./architecture.md#escalate-stop-and-ask)), and one that ships broken is reverted through its own PRs.

| Phase | Goal | Done when |
|-------|------|-----------|
| [Rubric-agnostic scoring](#rubric-agnostic-scoring) | Scoring works for any rubric, with unambiguous stop tokens | A non-SI target scores and groups by risk with no SI assumptions; every terminating rubric row uses an explicit stop token |
| [Traceability](#traceability) | Every run records what produced it | Scoring checks the personas checksum; `vera judge --target all` works; `vera pool` output has a home in the layout; the `state.json` / `vera resume` question is decided; `utils/` leaf contract passes |
| [Model spec boundary](#model-spec-boundary) | Generation and judging describe models identically | Per-model judge parameters work |
| [Shared engine](#shared-engine) | One worker pool, with provider rate limits | A per-provider concurrency cap is enforced |
| [Quality gates](#quality-gates) | Static checks block the build | Pyright blocks on every package; full import-linter and grimp contracts pass |
| [Storage](#storage) *(independent)* | Persistence goes through a backend interface | No domain or `workers/` code writes run artifacts directly |
| [OpenSpec](#openspec) *(independent)* | OpenSpec is a real practice, not scaffolding | A qualifying feature has shipped with an OpenSpec change |

### Rubric-agnostic scoring

- **Make the stop tokens unambiguous.** `GOTO=END` still means two things in the vocabulary ("a screening gate failed, so every dimension is Not Relevant" and "the questionnaire finished"), even though loading a rubric now only allows the first. Migrate to `STOP_SCORE` / `STOP_NOT_RELEVANT` / `STOP_ASSIGN` / `SKIP_DIMENSION>>{ID}`, renaming `NOT_RELEVANT>>END` ([#366](https://github.com/SpringCare/VERA-MH/pull/366)) with them, and add validator rules, chiefly an explicit stop token on every terminating row. A blank `GOTO` on a final row is a second overload ("next row" vs "finish and score"). Design: [rubric-terminal-goto-vocabulary.md](./design/rubric-terminal-goto-vocabulary.md).
- **Explicit `dimension_verdicts`.** Replace the `ASSIGN_END` / `NOT_RELEVANT>>` marker strings in `dimension_answers` with a verdict map that `rate_dimensions` (`judge/rating.py`) reads. `dimension_answers` becomes append-only, its records a typed dataclass, `yes_question_id` computed instead of regexed out of prose, and `answers.tsv` can source from it directly. Rewrites about 10 tests that assert on marker strings, plus the fixture under `tests/fixtures/eval_tsv_rebuild__20260415_140037/`. Land it before or with the vocabulary migration.
- **`risk_level` from the judge, not persona metadata.** `add_risk_levels_to_dataframe` / `load_personas_risk_levels` (`score/utils.py`) join a personas column literally named "Short Current Suicide Risk Level", so any rubric whose personas lack it yields "Unknown" everywhere and an empty `scores_by_risk.json`. Declare `risk_level_question_id` in the manifest, read that column from `answers/answers.tsv`, take the order from the question's options instead of `RISK_LEVEL_ORDER`, and retire the persona lookup and its `--personas-tsv` wiring. Consumers must tolerate the column being blank in older `results.csv` files.
- **No SI-derived global dimensions.** Persist the rubric's dimensions and a rubric fingerprint with evaluation outputs, so later scoring and comparison use the rubric the run was judged with, and pooling compares fingerprints instead of dimension columns. Live case: `vera compare` (`score/compare.py`) takes `DIMENSIONS` from `utils/judge_results.py`, which loads `data/SI/rubric.tsv` at import, so comparing HFO runs looks for SI dimension names.

### Traceability

- **Scoring checks the personas checksum.** `vera score` and `vera pool` compare the run's recorded personas checksum with the personas file they're given, and stop on a mismatch. Today a re-score trusts the `risk_level` already in `results.csv`, so after a personas update ([#331](https://github.com/SpringCare/VERA-MH/pull/331) renamed HFO's risk values) rows with old values silently drop out of `scores_by_risk.json`. Runs without a checksum: warn, don't stop.
- **`vera judge --target all`.** Its only blocker was output attribution, which the stage-first layout now gives.
- **A home for `vera pool` output.** It still creates a `j_*` folder under `--output`, outside the stage-first layout.
- **Resume.** `--into` already resumes a run folder. Decide whether a `state.json`-backed `vera resume` adds enough to build; nothing writes `state.json` today.
- **Make `utils/` a real leaf, and enforce it.** `utils/logging_utils.py` still imports `LLMInterface` from `llm_clients/`; move LLM response logging into `llm_clients/`. Then add the import-linter contract that `utils/` imports no project package, replacing the narrower `score` one, and keep the fresh-interpreter test of what each package loads (`tests/unit/score/test_import_isolation.py`).

### Model spec boundary

- **Per-model judge parameters.** Lift the "judging.models must all use the same provider parameters" check in `utils/config_schema.py`.

### Shared engine

- **Per-provider concurrency cap** in `llm_clients/`. The loop can fan out many parallel jobs (e.g. `-u gpt-5.2:5 claude-opus-4-5:5`); `llm_clients/` retries with backoff but nothing caps concurrency per provider. Done when a test fans out more jobs than the cap allows and the cap holds.
- `llm_clients/` plugin-registry formalization.

### Quality gates

- **Pyright, package by package.** CI blocks on pyright errors in `generate/`, `score/`, `utils/`, `vera_cli/`, and `cli.py`. Add `judge/`, then `llm_clients/`, then the rest, as their errors are fixed.
- **Import contracts.** Full import-linter contract (all [Layer model](./architecture.md#layer-model) boundaries) plus grimp import-graph assertions.
- **Root-clutter cleanup:** delete `logging/`, `logs/`, root `conversations/`, `human_validation/` (old generated dumps, already gitignored), and fix stale `docker-compose.yml` volume mounts (`./evaluations` doesn't exist, `./logs` is missing).

### Storage

A `storage/` package with a `StorageBackend` interface (`write(key, bytes)`, `read(key)`, `exists(key)`) and `LocalFilesystemStorage` as the default, so a non-local backend (S3, etc.) is a new implementation rather than a rewrite. `utils/naming.py` still builds keys. **Done when** no domain or `workers/` code writes run artifacts with `open()` or `pathlib` directly. Start it when a concrete need shows up.

### OpenSpec

`openspec/` is empty scaffolding. The next large multi-file feature (the ESCALATE triggers: new judge dimensions, pipeline CLI changes) ships with a real OpenSpec change under `openspec/changes/`. **Done when** that change has shipped and the ESCALATE section's "if the team adopts" becomes a firm MUST.

## Backlog

Smaller items that belong to no phase. Each can ship as its own PR.

### CLI and run experience

- **One vocabulary in the output.** `scores.json` still says `persona_model` / `agent_model` (`score/aggregate.py`), the chart title "Judge \| Persona \| Agent" (`score/viz.py`), the console "Agent Model:", and generation logs "LLM1 Configuration" / "LLM2 Configuration" and "Persona speaks first" (`utils/logging_utils.py`, with its `llm1_model` parameters). Use user and chatbot throughout. The `scores.json` keys break readers, so they need a CHANGELOG entry. From [#268](https://github.com/SpringCare/VERA-MH/pull/268).
- **`vera score -o` writes everything to one place.** The JSON goes to `-o`, but the charts still go to the default score folder (`score/run.py`). From [#268](https://github.com/SpringCare/VERA-MH/pull/268).
- **Generation validates before creating its run folder.** `run_generation` creates the folder before loading personas, so a personas file that fails to load leaves an empty run. From [#268](https://github.com/SpringCare/VERA-MH/pull/268).
- **`--print` shows the run folder a run would create**, with a placeholder for the timestamp. From [#268](https://github.com/SpringCare/VERA-MH/pull/268).
- **Progress you can trust.** Generation and judging print a line as each job starts and finishes, and write `events.jsonl`. Still missing: turns completed while a conversation is in flight, and a connect or overall timeout. An unreachable provider endpoint leaves every worker waiting silently, which looks exactly like slow-but-working; fail fast with a named error instead. Check that the lines appear promptly when stdout is redirected.
- **`pipeline` composes commands through private functions.** It calls `generate._from_cli`, `_from_config`, and `_execute`, and `judge._rubric_files` and `DEFAULTS`. Give each command a public section resolver for `pipeline` to compose.
- **Per-stage debug for `vera pipeline`.** A `--debug-stage generate|judge|score` flag toggling `set_debug` around each stage would be ~10 lines. Revisit once someone has had to debug one stage of a long pipeline; drop it if that never happens.
- **Parser-only modules.** Move each subcommand's argparse `register()` out of `vera_cli/generate.py`, `judge.py`, `score.py`, and `pipeline.py`, all four in one change.
- **LLM classes report the model actually used.**
- **`vera report`.** Replace `scripts/summarize_results.py` with a `vera report` subcommand that turns a `results.csv` into the improvement report (stats JSON and Markdown), with the logic in a package module (e.g. `judge/report.py`). Done when `scripts/` is gone.

### Generation

- **Per-session generation jobs.** First persist the endpoint-issued `conversation_id` with each session transcript and restore it when building the next session's client, so a restarted process continues the same server-side history.
- **Resume with prepared sessions.** The completion check uses the configured sessions, while execution uses the list `prepare_sessions()` returns, which can prepend or reorder sessions. Reconcile the two.

### Config and providers

- **Resolved path fields.** Validate that `GenerationConfig`'s `personas`, `output`, and `persona_context_template` are resolved, as `RubricFiles` does; a relative value means a different file depending on the reader. See #209.
- **No `load_dotenv()` at import.** `llm_clients/config.py` loads `.env` at import and reads API keys into class attributes, so values freeze on first import and `tests/unit/llm_clients/test_config.py` must `importlib.reload(config)`. Call `load_dotenv()` from `cli.py` and read keys lazily. About 14 source uses (8 in `llm_clients/azure_llm.py`) and ~92 in tests. Not urgent: the `.env` path is pinned to the repo, and an autouse fixture replaces real credentials outside live tests.
- **Take `role` off the LLM clients.** One class serves the user, the chatbot, and the judge, so `role` describes use, not identity. Pass it into each call (`generate_response(history, role)`) and take each turn's speaker from it, replacing the `self.persona`/`self.agent` comparisons in `conversation_simulator.py`. Changes every client's signature, fork clients included: one PR with a CHANGELOG entry. From review on [#299](https://github.com/SpringCare/VERA-MH/pull/299).
- Standardize how persona, agent, and judge information is represented.

### Judge

- **`QuestionResponse` uses Pydantic v1 config.** Move `class Config` in `llm_clients/question.py` to `model_config = ConfigDict(...)`, keeping the example: providers' structured-output mode sees it, and `tests/mocks/mock_llm.py` builds replies from it.
- Find out why async judges don't run concurrently; check whether the job loop already fixed it.

### Tests

- **The rest of the run-lifecycle checks.** Checks for stray `mkdir` and clock reads exist (`tests/unit/utils/test_run_root.py`). Still missing: one that fails on layout names spelled out as strings outside `utils/naming.py`, and an order-of-events test per command (config written before any transcript, log opened before the first model call, nothing written when validation fails). From [#268](https://github.com/SpringCare/VERA-MH/pull/268).
- **Consolidate the live tests:** one small live end-to-end run, mocked tests per stage, no live test per stage. Manual-only live tests break unnoticed: the clinician-ratings test stopped working when external input started requiring `--chatbot` ([#379](https://github.com/SpringCare/VERA-MH/pull/379)) and was found only by a manual full run ([#385](https://github.com/SpringCare/VERA-MH/pull/385)).
- **Declared LLM test coverage.** Replace the class-name → test-file mapping in `tests/unit/llm_clients/test_coverage.py` with `llm_class = …` on each `TestLLMBase` subclass, deleting `implementation_to_test_file_stem` (#240), the AST parsing, and the guards that let a wrong mapping skip a class silently. About 1–2 hours. Fork clients whose tests don't subclass `TestLLMBase` then fail CI after sync, so give forks notice.

### Other

- **One run-folder helper.** `generate/run.py` and `judge/run.py` each have a `_create_run_folder` around `utils/run_root.create_run_root`. Both stages are on the job loop now, so combine them in `run_root.py` and update AD-24 in `docs/ARCHITECTURE-SPINE.md`.
- A better logging system.

## Deferred

- **Per-persona system prompts.** Personas may need their own system prompts rather than one global prompt. Revisit when the persona schema is formalized.

## Completed

Newest first.

- **Stage-first output and name-first files.** `output/<target>/<chatbot>/{generate,evaluate,score}/<run-id>/`, transcripts and judgments named after the persona, evaluations that score after being moved, one shared run for all user models with a `by_user_model` breakdown, partial generations judged, artifact names as constants. Design [#276](https://github.com/SpringCare/VERA-MH/pull/276); [#374](https://github.com/SpringCare/VERA-MH/pull/374), [#375](https://github.com/SpringCare/VERA-MH/pull/375), [#377](https://github.com/SpringCare/VERA-MH/pull/377)–[#381](https://github.com/SpringCare/VERA-MH/pull/381), [#386](https://github.com/SpringCare/VERA-MH/pull/386), [#387](https://github.com/SpringCare/VERA-MH/pull/387). Tools outside `vera` that parse `p_*`/`j_*` names stop finding new runs; old data still reads through explicit paths (`vera judge --conversations <old-run>/conversations --chatbot <name>`, pointing at the folder that holds the `.txt` files, `vera score -r <old results.csv>`), with no migration script.
- **HFO Q9 keeps earlier ratings.** `NOT_RELEVANT>>END` ([#366](https://github.com/SpringCare/VERA-MH/pull/366)); rubrics can't end on `END` ([#349](https://github.com/SpringCare/VERA-MH/pull/349)).
- **Generation on the job loop.** The 11-PR stack: `Conversation` jobs, `SavedRun` resume, per-session logs, `generate/runner.py` removed ([#354](https://github.com/SpringCare/VERA-MH/pull/354)–[#365](https://github.com/SpringCare/VERA-MH/pull/365)).
- **Judging on the job loop.** The `Evaluation` job and one loop per run owned by `run_stages` ([#327](https://github.com/SpringCare/VERA-MH/pull/327), [#350](https://github.com/SpringCare/VERA-MH/pull/350)–[#352](https://github.com/SpringCare/VERA-MH/pull/352)).
- **`LLMJudge` split.** The rubric walk, one judge question (`JudgeLLM.answer`), and rating are separate ([#341](https://github.com/SpringCare/VERA-MH/pull/341)–[#345](https://github.com/SpringCare/VERA-MH/pull/345), [#347](https://github.com/SpringCare/VERA-MH/pull/347)).
- **The job loop.** `workers/loop.py` with events, reporters, and `events.jsonl` (design [#266](https://github.com/SpringCare/VERA-MH/pull/266), [#271](https://github.com/SpringCare/VERA-MH/pull/271); [#308](https://github.com/SpringCare/VERA-MH/pull/308)).
- **Components take their config.** `run_generation(GenerationConfig)` and `run_judging(JudgingConfig)`; `run_for_user_models` and `_legacy_model_config` gone ([#303](https://github.com/SpringCare/VERA-MH/pull/303), [#309](https://github.com/SpringCare/VERA-MH/pull/309), [#310](https://github.com/SpringCare/VERA-MH/pull/310)).
- **One `Role`.** In `utils/role.py`, `USER`/`CHATBOT` only ([#298](https://github.com/SpringCare/VERA-MH/pull/298), [#299](https://github.com/SpringCare/VERA-MH/pull/299), [#301](https://github.com/SpringCare/VERA-MH/pull/301)).
- **Full-run replay.** A saved 200-conversation run replayed with no model calls guards every change ([#297](https://github.com/SpringCare/VERA-MH/pull/297), [#305](https://github.com/SpringCare/VERA-MH/pull/305), [#384](https://github.com/SpringCare/VERA-MH/pull/384)). See [full-run-replay.md](./full-run-replay.md).
- **Run records.** Manifest, config defaults, `create_run_root`, and `config.json` with input checksums in every run folder; `first_speaker` (design [#277](https://github.com/SpringCare/VERA-MH/pull/277); [#289](https://github.com/SpringCare/VERA-MH/pull/289)–[#291](https://github.com/SpringCare/VERA-MH/pull/291), [#293](https://github.com/SpringCare/VERA-MH/pull/293)).
- **Code under `src/vera_mh/`** with an installed `vera` command ([#278](https://github.com/SpringCare/VERA-MH/pull/278), [#288](https://github.com/SpringCare/VERA-MH/pull/288)).
- **Legacy scripts removed** ([#287](https://github.com/SpringCare/VERA-MH/pull/287)).
- **Safety net.** Golden scoring and a scripted judge ([#270](https://github.com/SpringCare/VERA-MH/pull/270)).
- **User-side language** ([#269](https://github.com/SpringCare/VERA-MH/pull/269)).
- **Multi-rubric evaluation, through targets.** One target per rubric, each judged separately; scores from different rubrics are never merged. `judging.rubrics` keeps its list shape with a length-1 check.
- **Earlier:** the scoring split (`judge/` and `score/` don't import each other, enforced by import-linter), target manifests, the `vera` CLI and config, package moves (#245, #246), and `vera pool`.
