# VERA-MH developer guide

VERA-MH evaluates a chatbot by simulating conversations, judging the
transcripts with a rubric, and turning the ratings into scores. A **target**
such as SI or HFO supplies the personas, prompts, and rubric. A **persona**
describes the person in the conversation. The **user model** plays that
persona, the **chatbot** is the system under test, and the **judge model**
evaluates the transcript. [Targets and personas](targets.md)

For setup, follow the [quick start](../README.md#quick-start). The repository
pins Python in [`.python-version`](../.python-version), and `uv sync` installs
the `vera` command. After setup, `uv run vera --help` shows the available
commands without making any model calls.

## Follow one run through the code

[`cli.py`](../src/vera_mh/cli.py) dispatches the command. The
[`vera_cli/` adapters](../src/vera_mh/vera_cli/README.md) resolve flags or a
JSON config, apply defaults, validate inputs, and pass typed settings to the
domain functions. For a pipeline, the path to the transcripts comes from
generation, and the path to `results.csv` comes from judging.
[Pipeline input resolution](pipeline.md)

```mermaid
flowchart LR
    A["Generate"] -->|Transcripts| B["Judge"]
    B -->|results.csv| C["Score"]
    B -->|Results from multiple user models| D["Pool and score"]
```

| Stage | What it does | Where to read next |
|---|---|---|
| Generate | Loads persona prompts and creates one run folder, with a transcript subfolder for each user model. One `Conversation` job covers a persona and repeat. It runs the sessions in order with the same clients and saves one transcript per session, all together once every session succeeds. | [Generation call chain and data types](../src/vera_mh/generate/README.md) |
| Judge | Creates one `Evaluation` job per transcript, judge model, and instance. Each job walks the rubric and writes a TSV. The stage builds `results.csv` and `answers.tsv` from the saved evaluations. | [Judging call chain and outputs](../src/vera_mh/judge/README.md) |
| Score and pool | Scoring reads ratings from `results.csv`. All user models share one evaluation, so scoring writes one combined score, plus a `by_user_model` breakdown when a run has several user models. `vera pool` combines separate evaluations. | [Scoring and pooling](scoring.md) |

Generation and judging share [`JobLoop`](../src/vera_mh/workers/loop.py) for
concurrency, completion checks, and reporting. Each describes its jobs as a
stage, and `run_stages` in `vera_mh/run.py` creates the loop for that stage's
folder. The loop reports job progress in the terminal and
writes `events.jsonl` through its reporters. On `--into`, generation checks
saved transcripts and judging checks for each evaluation's TSV. New run
folders also record the resolved settings and input checksums in
`config.json`.
[Output paths and resume flags](cli.md)

## Find the right place to make a change

| If you're changing… | Start here |
|---|---|
| A flag, default, or config field | Read the [CLI adapter guide](../src/vera_mh/vera_cli/README.md) and find the canonical types in [`utils/config_schema.py`](../src/vera_mh/utils/config_schema.py). |
| Personas, prompts, or the rubric | Check the [target bundle](targets.md) and the [guide to creating an evaluation](create-an-evaluation.md). The [rubric reference](rubric.md) explains question routing. |
| A model provider or chatbot endpoint | Start in [`llm_clients/`](../src/vera_mh/llm_clients/) and read the [chatbot integration guide](evaluating.md). |
| A filename, run folder, or saved config | Read the [architecture's data flow and artifacts](architecture.md#data-flow-and-artifacts) and the [CLI reference](cli.md). |

## Verify a change

- Read [the contributor conventions](../AGENTS.md) before editing. Use the
  [architecture](architecture.md) to check package boundaries and stable
  interfaces.
- Look under [`tests/unit/`](../tests/unit/) for the stage you're changing and
  [`tests/integration/`](../tests/integration/) for command and pipeline
  coverage. GitHub PR checks run unit tests, including the committed replay
  slice. You can run mocked integration on a branch through the
  [CI workflow](../.github/workflows/ci.yml) using `workflow_dispatch`.
- For changes to prompts, transcripts, ratings, or scores, use the matching
  guard in [Changing the code without changing the results](safe-changes.md).
  The [full-run replay guide](full-run-replay.md) explains how to investigate
  output differences.
