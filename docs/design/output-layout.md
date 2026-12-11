# One folder per run, organized by stage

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

To find the result of one run you need four timestamps, and nothing groups them. The target layout in architecture.md tidies the names (`c_<chatbot>/u_<user>_<sha>_<ts>/`, `pooled/`) but keeps the same split: one run folder per user model, plus a separate pooled folder for the score that matters.

That split mirrors how the code used to run (one generation pool and one judging pool per user model), not what a run is. With the pipeline as one job list across all user models ([job-loop.md](./job-loop.md)), a run is one thing: one model under test, one set of settings, every user model's conversations, judged and scored together.

## Proposal

A new run gets a root directory under its target and chatbot model. In the
example below, `20261015-194125_3f9a1c/` is the run root and its folder name is the
run ID, built from the start timestamp and a short config hash. The root holds the
shared config, progress, and event log. The `generate/` directory inside it holds
the transcripts and generation logs. Judging and scoring for the same run write
to sibling directories, and `--into <run>` points to the run root.

```
output/
└── SI/                                      ← target: scores never cross this boundary
    └── gpt-5.4/                             ← model under test: every run against it
        └── 20261015-194125_3f9a1c/          ← run root (its folder name is the run ID)
            ├── config.json                  ← resolved settings and output layout version, written once
            ├── config.json.sha256
            ├── state.json                   ← resume progress
            ├── events.jsonl                 ← what happened, for scripts (terminal-interface.md)
            ├── generate/
            │   ├── gpt-5.2/                 ← one folder per user model
            │   │   ├── Brian__r001__chatbot-gpt-5.4__user-gpt-5.2__SI__20261015-194125_3f9a1c.txt
            │   │   └── logs/
            │   └── claude-opus-4-5/
            ├── judge/
            │   └── gpt-5.4_8d2e10/          ← one folder per judging: judge model, settings hash
            │       ├── evaluations/         ← one file per conversation
            │       ├── results.csv          ← every conversation, with a user_model column
            │       └── logs/
            └── score/
                └── gpt-5.4_8d2e10/          ← one folder per judging, same name
                    ├── scores.json          ← all user models together, and each one separately
                    ├── scores_by_risk.json
                    └── *.png
```

- **The run folder is the result.** Everything a run produced is under one path, and the headline score is always `score/<judging>/scores.json`. The separate `pooled/` folder goes away: scoring every user model together *is* the run's score, and `scores.json` also carries each user model's own numbers.
- **Stages mirror the code.** `generate/`, `judge/`, and `score/` match the packages and the `vera` commands, so where a file lives says which step wrote it. `vera judge --into <run>` adds a folder under `judge/`; `vera score --into <run>` adds one under `score/`.
- **Judging can be repeated.** A run's conversations can be judged again with another judge model or settings without touching the first judging: each gets its own `judge/<judge>_<hash>/` and matching `score/` folder. This replaces the standalone `evaluations/<config-sha256>/` grouping.
- **Model folders use model names.** `c_`, `u_`, `j_`, `p_`, `a_` existed so a flat folder name could say what each part was. Here a name's position in the tree says it, so folders are just model names.

## Transcript filenames

Write each generated transcript as plain text using
`<name>__r<repeat>__chatbot-<chatbot>__user-<user>__<target>__<run-id>.txt`.
The name comes first and the repeat is zero-padded to at least three digits.
`chatbot` labels the model under test and `user` labels the model playing the named
character. The target and run ID identify the transcript when it is copied out
of the run folder. The run's `config.json` holds the full resolved settings.
This proposal keeps the existing plain-text transcript format.

Use deterministic, filesystem-safe names that preserve readable text and
distinguish inputs that would otherwise collide, including case-only differences
on case-insensitive filesystems. Encode directory separators and occurrences of
the field separator within values. Generation, judging, and resume resolve the
same transcript path from the run and conversation metadata. The random filename
tag goes away, and resume no longer needs to infer progress from a filename
pattern that can miss names with spaces or dots.

## Shared output naming and layout versions

Put the output naming rules in `utils/output_layout.py`. The module takes
structured metadata and returns paths for run, stage, and model folders,
transcripts, evaluations, score files, charts, logs, and run metadata. It owns
field order, labels, encoding, extensions, and fixed names. Every command uses
it to locate and write run artifacts. The run lifecycle still owns filesystem
operations. For example, `create_run_root` gets the run path from the module and
creates it.

New runs record an integer `output_layout_version` in the immutable root
`config.json`, starting at `1` for this layout. Keep the root `config.json` at a
fixed path so commands can read the version before resolving other paths.
Commands opening an existing run use that run's recorded version, including
when resuming or adding a judging. A change to the on-disk naming or directory
structure increments the version for new runs. The shared module retains the
path rules for supported older versions. During the deprecation window, existing
runs without a version can be opened by explicit path using the legacy layout.
An unknown version produces an error before any artifacts are written.

## What changes elsewhere

| Today or in the current target | With this layout |
|---|---|
| One run root per user model | One per run; `create_run_root` (run-lifecycle.md) is called once per invocation |
| `pooled/` folder and `vera pool` for the headline score | The run's own `score/`; `vera pool` remains only for combining *different* runs |
| User model read from the folder name | An explicit `user-…` field in transcript filenames and a `user_model` column in `results.csv` |
| Standalone judging in `evaluations/<config-sha256>/` | A new `judge/` folder inside the run that produced the conversations |
| `--into <run>` resumes one user model's generation | `--into <run>` resumes the whole run: missing conversations, then missing evaluations and scores |

## Open questions

1. **Stage folders or artifact folders?** `generate/`, `judge/`, `score/` mirror the code and commands. The alternative names what's inside (`conversations/`, `evaluations/`, `scores/`). Proposal: stages, so the layout and the code read the same way.
2. **Judging names.** `gpt-5.4_8d2e10` (judge model plus a hash of its settings) keeps repeat judgings apart. Two judge models in one judging (today's `-j a:1 b:1`) would need a joined name; `+`-joined like today, or one judging per judge model?
3. **Conversations from elsewhere.** Judging transcripts that `vera generate` didn't produce has no run to nest under. A run folder with no `generate/` (its `config.json` naming the transcript folder), or a separate `output/<target>/external/`?
4. **Combining runs.** Pooling two different runs (for example, two days of the same configuration) still needs a home. Under the model under test (`gpt-5.4/pooled/…`), or only as an explicit output path?
5. **Old folders.** Should there also be a conversion script for pre-versioned runs? The shared layout module handles them during the deprecation window described in run-lifecycle.md.
