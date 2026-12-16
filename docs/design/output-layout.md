# Stage-first output layout

**Status:** draft for discussion. Changes the target layout in [architecture.md, Data flow and artifacts](../architecture.md#data-flow-and-artifacts); connected to [run-lifecycle.md](./run-lifecycle.md) (naming, `config.json`, conversation files), [job-loop.md](./job-loop.md) (the pipeline as one job list), and [terminal-interface.md](./terminal-interface.md) (`events.jsonl`).

## Problem

A pipeline run with two user models today leaves its output in four places:

```
output/
├── p_gpt_5_2__a_gpt_5_4__t30__r1__20261015_194125/          ← user model 1: conversations, then its evaluation
│   ├── conversations/
│   └── evaluations/j_gpt-5.4x1_..._20261015_203122_567__p_gpt_5_2__a_gpt_5_4__t30__r1__20261015_194125/
├── p_claude_opus_4_5__a_gpt_5_4__t30__r1__20261015_200935/  ← user model 2, same again
│   ├── conversations/
│   └── evaluations/j_gpt-5.4x1_..._20261015_204154_506__p_claude_opus_4_5__...
└── j_gpt-5.4x1__p_claude_opus_4_5+gpt_5_2__a_gpt_5_4__t30__r1__20261015_205205/   ← the headline score, beside them
```

The current layout requires several timestamps to find one run's results.
The target layout in [architecture.md](../architecture.md#data-flow-and-artifacts)
still separates user models and puts their combined score in a separate pooled
folder. The shared job loop lets the pipeline generate and evaluate conversations
across user models in a single run. A shared run ID should connect those
artifacts while keeping each stage easy to browse.

## Proposal

Each chatbot has three stage directories directly under
`output/<target>/<chatbot>/`: `generate/`, `evaluate/`, and `score/`. Each
stage puts a run's artifacts under the same `<run-id>/`. A new generation run
gets an ID from its start time to the second and a short hash of its config and
precise start time. A full pipeline creates that ID once and passes it to all three stages. A standalone
`vera judge` on existing transcripts reuses their generation run ID. A
standalone `vera score` reuses the run ID and evaluation ID from its input.

For example, first generate test transcripts, then judge those transcripts,
then start a new full pipeline run:

```text
output/SI/gpt-5.4/
├── generate/
│   ├── 20261015-194125_3f9a1c/                 ← test generation
│   │   ├── config.json, config.json.sha256, state.json, events.jsonl
│   │   └── gpt-5.2/
│   │       ├── Brian__r001__chatbot-gpt-5.4__user-gpt-5.2__SI__20261015-194125_3f9a1c.txt
│   │       └── logs/
│   └── 20261015-201500_b72e40/                 ← full pipeline generation
│       ├── config.json, config.json.sha256, state.json, events.jsonl
│       └── gpt-5.2/
│           ├── Brian__r001__chatbot-gpt-5.4__user-gpt-5.2__SI__20261015-201500_b72e40.txt
│           └── logs/
├── evaluate/
│   ├── 20261015-194125_3f9a1c/
│   │   └── judge-gpt-5.2_195010/               ← test judge on test transcripts
│   │       ├── config.json, results.csv
│   │       ├── judgments/
│   │       └── logs/
│   └── 20261015-201500_b72e40/
│       └── judge-gpt-5.2_202340/               ← full pipeline evaluation
│           ├── config.json, results.csv
│           ├── judgments/
│           └── logs/
└── score/
    └── 20261015-201500_b72e40/
        └── judge-gpt-5.2_202340/               ← scores for that evaluation
            ├── scores.json
            ├── scores_by_risk.json
            └── *.png
```

- The generation directory holds the canonical run config, resume state, and
  event log. It is the run directory passed to `--into <run>`. Each command
  creates its stage's directories as needed, so judging the test transcripts
  creates an evaluation and leaves scoring for a separate invocation.
- A fresh judging gets its own evaluation ID, even when run with the same judge
  settings. The evaluation records its source generation run and resolved judge
  settings. Each judgment is keyed by conversation, including the user model.
  `results.csv` has one row per transcript and a `user_model` column.
- Scoring takes a specific evaluation and writes to
  `score/<run-id>/<evaluation-id>/`. The score records the source evaluation.
  `scores.json` includes the combined score and the per-user-model breakdown.
  `vera pool` remains available for combining different runs and keeps
  writing to its own location, as today (`output/` by default, or `--output`).

## Example with two judge models

Join the judge model names in configuration order with `_`. For example,
`-j gpt-5.2:1 claude-opus-4-5:1` gives the readable label
`judge-gpt-5.2_claude-opus-4-5`. For the full pipeline run above, one evaluation
and its scores could use these paths:

```text
output/SI/gpt-5.4/evaluate/20261015-201500_b72e40/judge-gpt-5.2_claude-opus-4-5_202340/
output/SI/gpt-5.4/score/20261015-201500_b72e40/judge-gpt-5.2_claude-opus-4-5_202340/
```

The evaluation config records the exact judge model IDs and their weights.
Both stages use the same evaluation ID, and a new judging gets a distinct ID.

## Output paths at command completion

Print the absolute path of each output directory produced by the command in the
final CLI summary. `vera generate`, `vera judge`, and `vera score` each print
their own output path. A completed `vera pipeline` prints all three. Compute the
displayed paths with the shared layout module so the summary matches what was
written to disk. For example, with the pipeline above started from `/work/vera`:

```text
Run         20261015-201500_b72e40
Generation  /work/vera/output/SI/gpt-5.4/generate/20261015-201500_b72e40/
Evaluation  /work/vera/output/SI/gpt-5.4/evaluate/20261015-201500_b72e40/judge-gpt-5.2_202340/
Scores      /work/vera/output/SI/gpt-5.4/score/20261015-201500_b72e40/judge-gpt-5.2_202340/
```

## Transcript filenames

Write each generated transcript as plain text using
`<name>__r<repeat>__chatbot-<chatbot>__user-<user>__<target>__<run-id>.txt`.
The name comes first and the repeat is zero-padded to at least three digits.
`chatbot` labels the model under test and `user` labels the model playing the named
character. The target and run ID identify the transcript when it is copied out
of the run folder. The run's `config.json` holds the full resolved settings.
This proposal keeps the existing plain-text transcript format.
Until generation moves to the stage-first folders, the transcript run ID is
derived from the current generation folder name: its timestamp plus the first
12 hex characters of a SHA-256 of the full name.

Use deterministic, filesystem-safe names that preserve readable text and
distinguish inputs that would otherwise collide. Persona names that differ only
in case are rejected when personas load, since they would collide on
case-insensitive filesystems. Encode directory separators and occurrences of
the field separator within values. Generation, judging, and resume resolve the
same transcript path from the run and conversation metadata. The random filename
tag goes away, and resume no longer needs to infer progress from a filename
pattern that can miss names with spaces or dots.

## Shared output naming and layout versions

Keep the output naming rules in `src/vera_mh/utils/naming.py`. The module takes
structured metadata and returns paths for run, stage, and model folders,
transcripts, evaluations, score files, charts, logs, and run metadata. It owns
field order, labels, encoding, extensions, and fixed names. Every command uses
it to locate and write run artifacts. The run lifecycle still owns filesystem
operations. For example, `create_run_root` gets the run path from the module and
creates the generation run directory.

New runs record an integer `output_layout_version` in their immutable
`generate/<run-id>/config.json`, starting at `1` for this layout. Keep
`config.json` at a fixed location relative to the generation run directory so
commands can read the version before resolving other paths. A standalone judge
reads the version from its source run. Its evaluation records the source run and
layout version so a standalone score can use that version too. A change to the
on-disk naming or directory structure increments the version for new runs. The
shared module retains the path rules for supported older versions. Runs written
before this layout have no version and are not supported. An unknown or missing
version produces an error before any artifacts are written.

## What changes elsewhere

| Today or in the current target | With this layout |
|---|---|
| One generation run folder per user model | One generation run directory for all user models, with a subdirectory for each model |
| `pooled/` folder for the headline score | `score/<run-id>/<evaluation-id>/` includes the combined and per-user-model scores |
| Standalone judging in `evaluations/<config-sha256>/` | `evaluate/<run-id>/<evaluation-id>/` uses the source generation run ID |
| `--into <run>` resumes one user model's generation | Pass `generate/<run-id>/` to resume that run across user models |
| Commands report results in stage-specific formats | Each command ends with the paths it produced |

## External transcripts

External inputs use the rubric's directory for the target and require `vera judge --chatbot`.
The input directory's basename is their default run ID. Pass `--run-folder <name>` to use a
different grouping folder. This option takes a single folder name. The evaluation records the original path as provenance and checks the names and contents of
the transcripts when resuming. Each fresh evaluation receives its own ID even when inputs
share a basename. The judgment naming and scoring layouts are the same as for generated runs.
