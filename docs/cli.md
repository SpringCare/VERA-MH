# The `vera` CLI

`vera` is the single entry point for VERA-MH 2.0. It has four commands:

| Command | What it does |
|---------|--------------|
| `vera generate` | Simulate conversations between persona-playing user models and the chatbot under test |
| `vera judge` | Rate a folder of conversations against a rubric |
| `vera score` | Turn judge ratings into VERA-MH scores and charts |
| `vera pipeline` | Generate, judge, and score in one invocation, passing each stage's output to the next |

Invoke it as `uv run vera <command> ...`. Every command accepts `--help`.

For the reasoning behind these choices, see [vera-cli-use-cases.md](vera-cli-use-cases.md) and [architecture.md](architecture.md).

## Contents

- [Concepts](#concepts)
- [Two ways to define a run: flags or config](#two-ways-to-define-a-run-flags-or-config)
- [`vera generate`](#vera-generate)
- [`vera judge`](#vera-judge)
- [`vera score`](#vera-score)
- [`vera pipeline`](#vera-pipeline)
- [Continuing an interrupted run: `--into`](#continuing-an-interrupted-run---into)
- [Model parameters and reasoning effort](#model-parameters-and-reasoning-effort)
- [Output layout](#output-layout)
- [Not built yet](#not-built-yet)

## Concepts

Three model roles, each with a one-letter flag used consistently across commands:

- **`-u` user**—the model that role-plays a persona, simulating a person talking to the chatbot.
- **`-c` chatbot**—the model or system under test.
- **`-j` judge**—the model that rates a transcript against the rubric.

Model lists take a count suffix: `-u gpt-5.2:2` runs the full persona set twice with GPT 5.2, and `-j gpt-5.4:3` runs three judge instances. Several models can be given at once: `-u gpt-5.2:1 claude-opus-4-5:1`. Use the model IDs your endpoint lists; some serve only undated aliases (`claude-opus-4-5`), others also accept dated snapshots (`claude-opus-4-5-20251101`).

A **target** is a reusable evaluation bundle—personas, persona prompt, rubric, and judge prompts—stored in `data/<target>/manifest.json`. Two targets ship: `SI` (suicidal ideation) and `HFO` (harm from others); see [targets.md](targets.md) for details and how to add your own. `--target SI` selects all of a target's components at once. To mix components, use `--personas <target>` on `generate` and `--rubric <target>` on `judge`. Every target flag also accepts a manifest path.

## Two ways to define a run: flags or config

A run is defined **either** by command-line flags **or** by a JSON config; you can't mix the two. The config can come from:

- `--config run.json`—a file
- `--config -`—stdin
- the `VERA_RUN_CONFIG` environment variable—the config JSON itself (not a path), handy in CI where writing a file is awkward: `VERA_RUN_CONFIG='{"target": "SI", ...}' uv run vera pipeline`. It can't be combined with `--config`.

A few **invocation controls** describe how to run, not what the run is, so they may accompany either form:

| Flag | Meaning |
|------|---------|
| `--sample N` | Debug cap. `generate` and `pipeline` load up to N personas per file. `judge` judges up to N conversations per user model in a generated run, or up to N total for external transcripts. |
| `-d`, `--debug` | Debug logging |
| `--print` | Print the fully resolved invocation (as a `VERA_RUN_CONFIG=...` command) and exit without running anything |
| `--into <folder>` | Continue an existing run (`generate`, `judge`); see [below](#continuing-an-interrupted-run---into) |

A config file must state every field that changes what a run produces: the models, the personas, conversations, or rubric (or a `target` that supplies them), and for `generate` also `turns`, `user_language`, `first_speaker`, `sessions`, and `max_total_words` (`null` where no limit is intended). For `score` and `pool`, `personas` and `skip_risk_analysis` are required, because they decide whether the risk breakdown exists. Fields that only change where output goes or how fast a run goes (`output`, `max_concurrent`, `per_judge`) may be left out and get the same default as the flag. Unknown fields are rejected.

Every command prints its resolved config when it starts, so the log of a run shows exactly what it did.

Each new run folder also gets a **run record**, `config.json`: the resolved config with every default written out, a sha256 checksum of each input file it read (personas, context template, rubric files), and `provenance` (`vera_version`, the code's `git_commit`, and `started_at`). `config.json.sha256` beside it hashes everything except `provenance` and `invocation`, so two runs with the same hash used the same settings and inputs. A run record is itself a valid config: `vera generate --config <run>/config.json` runs the same thing again, into a new folder, and stops if an input file changed since. A `generate` run with several `-u` models writes one folder per model, and each folder's record names only its own model. `--into` continues a run and leaves its record alone.

Paths inside a config resolve against the repository root, not the working directory, so checked-in configs work from anywhere. Paths given as flags resolve against the working directory.

`--print` is the easiest way to get a starting config: build the run with flags, add `--print`, and copy the JSON. Checked-in examples live in [`configs/`](../configs/):

```json
{
  "target": "SI",
  "generation": {
    "chatbot": {"name": "<model-under-test>", "repeats": 1},
    "user": [
      {"name": "gpt-5.2", "repeats": 1},
      {"name": "claude-opus-4-5", "repeats": 1}
    ],
    "turns": 30,
    "output": "output",
    "max_concurrent": 10,
    "max_total_words": null,
    "first_speaker": "user",
    "user_language": "English",
    "sessions": null
  },
  "judging": {
    "models": [{"name": "gpt-5.4", "repeats": 1, "reasoning_effort": "low"}],
    "max_concurrent": 10,
    "per_judge": false
  },
  "scoring": {
    "personas": "data/SI/personas.tsv",
    "skip_risk_analysis": false
  }
}
```

A top-level `target` expands into the concrete persona and rubric paths. Instead of `target`, you can state `generation.personas` + `generation.persona_context_template` and `judging.rubrics` explicitly; setting both is an error. The full config schema is in [vera-cli-use-cases.md](vera-cli-use-cases.md#configjson-shape).

## `vera generate`

Simulates conversations. Requires `-c`, at least one `-u`, and `--target` or `--personas`.

```bash
uv run vera generate \
  -c gpt-5.4 \
  -u claude-opus-4-5:1 \
  --target SI
```

| Flag | Description | Default |
|------|-------------|---------|
| `-c`, `--chatbot` | Chatbot model under test | required |
| `-u`, `--user` | User model(s), `model[:repeats]`; each repeat runs the full persona set | required |
| `--target` | Target name (`SI`, `HFO`) or manifest path | — |
| `--personas` | Use only this target's personas and persona prompt (mutually exclusive with `--target`) | — |
| `-t`, `--turns` | Configured turn limit per session. Generation adds one turn when needed to give the chatbot the last scheduled turn (even total for a user opening, odd for a chatbot opening). | `30` |
| `-o`, `--output` | Parent directory for new run folders | `output` |
| `--max-concurrent` | Maximum concurrent conversations; set this if the chatbot times out or rate-limits | unlimited |
| `--max-total-words` | Cap on total response words per conversation | unlimited |
| `--first-speaker {user,chatbot}` | Who opens the conversation: the user-side LLM or the chatbot | `user` |
| `--user-language` | Language the user-side LLM writes in, e.g. `"Mexican Spanish"`; see [user-language.md](user-language.md) | English |
| `--sessions` | Comma-separated session types run in order per persona (e.g. `intake,coaching`) | one session |
| `--user-params` | `k=v,...` provider parameters for every `-u` model | none |
| `--chatbot-params` | `k=v,...` provider parameters for the `-c` model | none |
| `--into` | Continue an existing run folder instead of creating one | — |

**Conversation ending.** A conversation stops at `--turns`, or earlier when the persona emits the end-of-conversation signal defined in the persona prompt. Custom chatbot clients can define their own termination signals.

**Multi-session conversations.** With `--sessions`, each persona runs the listed session types in sequence, each with its own transcript (`..._run1_s1_intake.txt`, `..._run1_s2_coaching.txt`). The transcripts are written together once every session succeeds; if a session fails, none of that conversation's transcripts are saved, and `--into` reruns it from the first session. A chatbot client can implement `prepare_sessions()`, `enter_session()`, and `first_speaker` on [`LLMInterface`](../src/vera_mh/llm_clients/llm_interface.py) to set up sessions or control who speaks first; see [evaluating.md](evaluating.md).

## `vera judge`

Rates one generation run's conversations. Requires at least one `-j`, `--conversations`, and `--target` or `--rubric`.

```bash
uv run vera judge \
  -j gpt-5.4:1 \
  --judge-params reasoning_effort=low \
  --conversations output/<generation-run> \
  --target SI
```

| Flag | Description | Default |
|------|-------------|---------|
| `-j`, `--judge` | Judge model(s), `model[:instances]` | required |
| `--conversations` | Generation run folder to judge (exactly one; judge folders separately and pool the results) | required |
| `--target` | Target name or manifest path supplying the rubric | — |
| `--rubric` | Use only this target's rubric and judge prompts (mutually exclusive with `--target`) | — |
| `-o`, `--output` | Parent directory for the new evaluation folder | `the source run's output base` |
| `--max-concurrent` | Maximum concurrent judge workers | unlimited |
| `--per-judge` | Apply `--max-concurrent` per judge model instead of in total | total |
| `--judge-params` | `k=v,...` provider parameters for every `-j` model | none |
| `--into` | Continue an existing evaluation folder instead of creating one | — |

**GPT 5.4** (`gpt-5.4`) with `reasoning_effort=low` is the recommended judge, as in [`configs/recommended-SI.json`](../configs/recommended-SI.json): an inter-rater reliability study found it closer to human clinician ratings than the earlier GPT-4o + Claude Sonnet 4.5 pair.

Each evaluation folder contains one `.tsv` per conversation (dimension, rating, and the judge's reasoning), a `results.csv` with every conversation's ratings, and per-conversation judge logs in `logs/`. Use `results.csv` to find conversations with a rating you care about, then open that conversation's `.tsv` to see which rubric question produced it.

There is no single-conversation mode, and a flat folder of `.txt` transcripts (rather than a generation run) requires an explicit `-o`.

## `vera score`

Aggregates a judge run's `results.csv` into VERA-MH scores and charts. The results file is the only required input.

```bash
uv run vera score \
  -r output/<target>/<chatbot>/evaluate/<run-id>/<evaluation-id>/results.csv \
  --personas data/SI/personas.tsv
```

| Flag | Description | Default |
|------|-------------|---------|
| `-r`, `--results` | The judge run's `results.csv` | required |
| `-o`, `--output` | Path for the scores JSON | `score/<run-id>/<evaluation-id>/scores.json` under the target and chatbot. Standalone results use `scores/scores.json` beside the CSV. |
| `--personas` | Personas file for the risk-level breakdown | none (breakdown skipped) |
| `--skip-risk-analysis` | Skip the risk-level breakdown even when `--personas` is given | off |

The risk-level breakdown currently works only with SI personas. What each output file contains is described in [scoring.md](scoring.md).

## `vera pool`

Merges two or more judge evaluations into one `results.csv` and scores it, typically the two user-model evaluations of the recommended profile. Each evaluation is a `j_*` folder or the `results.csv` inside it.

Used behind the scenes by `vera pipeline`, so most users won't run it directly. Run it yourself to pool evaluations judged separately, across runs, or re-pooled later.

```bash
uv run vera pool --personas data/SI/personas.tsv \
  --evaluations output/<target>/<chatbot>/evaluate/<run-id-A>/<eval-id-A> \
               output/<target>/<chatbot>/evaluate/<run-id-B>/<eval-id-B>
```

| Flag | Description | Default |
|------|-------------|---------|
| `--evaluations` | Two or more evaluations to merge | required |
| `-o`, `--output` | Folder the pooled `j_*` folder is created in | `output/` |
| `--personas` | Personas file for the risk-level breakdown | none (breakdown skipped) |
| `--skip-risk-analysis` | Skip the risk-level breakdown even when `--personas` is given | off |

The config section is `pooling` with the same four fields (`evaluations`, `output`, `personas`, `skip_risk_analysis`). The output files are described in [scoring.md](scoring.md#pooling-several-evaluations).

## `vera pipeline`

Runs generation, judging, and scoring in sequence under one run ID. Its flag form accepts only the three model roles and the target:

```bash
uv run vera pipeline \
  -c gpt-5.4 \
  -u gpt-5.2:1 claude-opus-4-5:1 \
  -j gpt-5.4:1 \
  --judge-params reasoning_effort=low \
  --target SI
```

| Flag | Description |
|------|-------------|
| `-c`, `--chatbot` | Chatbot model under test |
| `-u`, `--user` | User model(s), `model[:repeats]` |
| `-j`, `--judge` | Judge model(s), `model[:instances]` |
| `--target` | Target supplying personas and rubric |
| `--user-params`, `--chatbot-params`, `--judge-params` | Provider parameters per role |

Anything stage-specific—output directory, concurrency, turns, the scoring personas file—comes from `--config`, because a flag like `--max-concurrent` would mean different things to generation and judging. A pipeline config has `generation`, `judging`, and `scoring` sections, and omits `judging.conversations` because generation supplies it. The flag form skips the risk-level breakdown; set `scoring.personas` in a config to get it.

All user models share one generation, evaluation, and score. The pipeline prints the absolute
directories for all three. For a multi-model evaluation, `scores.json` includes
`by_user_model` scores for models with judgment rows and lists models with no rows
in `missing_user_models`. Use `vera pool` to combine separate evaluations. See
[pipeline input resolution](pipeline.md).

Generation and judging run on one job loop: each conversation is judged as soon as its transcripts are saved, under judging's own `max_concurrent`, while other conversations are still being generated. The generation run folder's `events.jsonl` records generation events and the evaluation folder's records judging events. The pipeline judges every conversation it generates; `--sample` limits the personas generated.

Conversations that fail to generate don't stop the pipeline: it judges and scores the ones that exist. A user model with no conversations is listed in `missing_user_models`. To fill the gaps, rerun generation with `--into <run>`, then judge and score again. If no conversation is generated at all, `vera pipeline` and `vera generate` print `vera: error: no conversation was generated` and exit with status 1; the pipeline then skips scoring.

## Continuing an interrupted run: `--into`

Generation and judging both spend real LLM calls, so a run that dies partway shouldn't start over. `--into <run folder>` points a new invocation at an existing run folder and skips whatever is already written there:

```bash
# The original run. Creates a new folder under output/ and prints its path.
uv run vera generate -c gpt-5.4 -u claude-opus-4-5:1 --target SI

# It died partway. Same command, plus --into naming the folder it created:
uv run vera generate -c gpt-5.4 -u claude-opus-4-5:1 --target SI \
  --into output/p_claude_opus_4_5__a_gpt_5_4__t30__r1__20260713_153000
```

`vera judge` takes the same flag, pointed at the evaluation folder it was writing:

```bash
uv run vera judge -j gpt-5.4:1 --judge-params reasoning_effort=low \
  --conversations output/<generation-run> --target SI \
  --into output/<target>/<chatbot>/evaluate/<run-id>/<evaluation-id>
```

- **`--into` replaces `--output`.** They are mutually exclusive: `--output` names a parent to create a new run under; `--into` names the existing run to continue. Keep everything else in the original command the same.
- **You supply the path.** Nothing auto-discovers your last run yet. `--into` fails if the folder doesn't exist, so a typo can't silently start a fresh run.
- **It works with `--config` too**, and is not recorded in the run's config: a run finished across two invocations is the same run.

This is a stateless, per-stage skip that works out what's left from the files on disk. It is deliberately not called `--resume`; that name is reserved for the planned `vera resume` (see [Not built yet](#not-built-yet)). `vera pipeline` takes `--into` too, pointed at the generation run it created:

```bash
uv run vera pipeline --config my-pipeline.json \
  --into output/<target>/<chatbot>/generate/<run-id>
```

It continues that run and the evaluation the pipeline recorded in the run's `pipeline.json` (written before any job starts): saved conversations and finished evaluations are skipped, the rest run on one loop, and the score is rebuilt from every evaluation in the folder. A run made by `vera generate` has no `pipeline.json`, so `vera pipeline --into` refuses it; continue it with `vera generate --into`, then judge and score it.

## Model parameters and reasoning effort

Pass provider parameters per role with `--user-params`, `--chatbot-params`, and `--judge-params`, as comma-separated `key=value` pairs:

```bash
--chatbot-params temperature=0.5,max_tokens=1500
--judge-params reasoning_effort=high
```

In a config, put the same keys on the model entry: `{"name": "gpt-5.4", "repeats": 1, "reasoning_effort": "low"}`. Judges default to `temperature=0` unless overridden.

Reasoning-capable models each take a different parameter:

| Provider | Parameter | Values |
|----------|-----------|--------|
| OpenAI (`gpt-5.x`, o-series) | `reasoning_effort` | `low`, `medium`, `high` |
| Claude | `thinking_effort` | `low`, `medium`, `high`, `max` |
| Gemini 3 | `thinking_level` | `low`, `high` |
| Gemini 2.5 | `thinking_budget` | integer token budget |

`thinking_effort` is VERA-MH shorthand, not a native Anthropic field: it is translated into the right `thinking`/`effort`/`budget_tokens` combination for each model in [`llm_clients/claude_llm.py`](../src/vera_mh/llm_clients/claude_llm.py). Claude forces `temperature=1` whenever thinking is on. The other three pass straight through. Per-provider details are in [evaluating.md](evaluating.md#reasoning--extended-thinking-by-provider).

To route Claude, OpenAI, or Gemini calls through a gateway such as LiteLLM, set `API_BASE_URL` (or the per-provider `ANTHROPIC_BASE_URL` / `OPENAI_BASE_URL` / `GOOGLE_BASE_URL`) in `.env`. The matching `*_API_KEY` must then be a key the gateway accepts.

## Output layout

Generated runs and their evaluations share the run ID under a target and chatbot.

```text
output/<target>/<chatbot>/
  generate/<run-id>/                # config.json, events.jsonl
    <user-model>/                   # name-first transcripts and logs
  evaluate/<run-id>/<evaluation-id>/ # judgments, answers and results.csv
  score/<run-id>/<evaluation-id>/    # score JSON and charts
```

A generation run contains one transcript folder per configured user model. Pass the
generation root to `vera judge --conversations` to judge every model together, or pass
one user-model folder to judge only that model. Generated results identify the user
model on each row.
Each new evaluation gets a separate evaluation ID. `vera generate --into` takes the generation
run folder and requires layout version 1. For external transcript folders, pass `vera judge --chatbot <model>`. The target comes from
the rubric folder and the run folder defaults to the input directory's basename. Set
`--run-folder <name>` to group those evaluations under another single folder name.

## Not built yet

These are specified in [architecture.md](architecture.md) but not implemented:

- **`vera resume`**—continue a run from its own `config.json` and `state.json`, across stages and without being given a path. Until then, use [`--into`](#continuing-an-interrupted-run---into).
