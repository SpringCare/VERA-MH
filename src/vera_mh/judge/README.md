# `judge`—how judging fits together

Judging asks a judge model a rubric's questions about each conversation, and
turns the answers into a rating per dimension. This page follows one
`vera judge` run through the code. For the rubric format itself, see
[How the Rubric Works](../../../docs/judge.md).

## The chain

```
vera judge                                   vera_cli/judge.py
  └─ run_judging(config)                     judge/run.py
       ├─ one Evaluation per conversation × judge model × instance
       ├─ JobLoop: runs them, a few at a time  workers/loop.py
       │    └─ Evaluation.run()               judge/evaluation.py
       │         └─ LLMJudge                  judge/llm_judge.py
       │              ├─ RubricConfig.walk    judge/rubric_config.py
       │              │    └─ JudgeLLM.answer  llm_clients/  (one question)
       │              └─ rate                 judge/rating.py
       └─ results.csv and answers.tsv, from every evaluation's files
```

Each step, top to bottom:

1. **`run_judging`** (`run.py`) is the whole run, done once. It loads the
   rubric and the conversations, creates the run folder (or continues one with
   `--into`), makes one `Evaluation` per conversation, judge model, and
   instance, and gives them to a `JobLoop`. When the loop is done, it writes
   `results.csv` and `answers.tsv` and prints a summary.
2. **`JobLoop`** (`workers/loop.py`) runs the evaluations, at most
   `max_concurrent` at a time (per judge model with `--per-judge`). It skips an
   evaluation that is already done, records each one as finished, skipped, or
   failed, and reports every event to the terminal and to `events.jsonl`. One
   evaluation failing never stops the others.
3. **`Evaluation`** (`evaluation.py`) is one unit of work: one judge instance
   judging one conversation. It's plain data (paths, model name, instance), so
   it could be sent to an external queue one day. It's done once its TSV
   exists; when it runs, it loads the rubric and the conversation and hands
   them to an `LLMJudge`.
4. **`LLMJudge`** (`llm_judge.py`) does the judging: it creates the judge's LLM
   client and log, walks the rubric, rates the answers, and saves the files.
5. **`RubricConfig.walk`** (`rubric_config.py`) goes through the rubric's
   questions, following each answer's route (`GOTO`) to the next question, and
   collects the answers by dimension. **`JudgeLLM.answer`** asks the judge one
   question and matches its reply to one of the question's options.
6. **`rate`** (`rating.py`) turns the collected answers into a rating per
   dimension. It's pure: no LLM, no files.

## What a run writes

In the evaluation run folder:

| File | Written by | What |
|---|---|---|
| `<conversation>_<judge>_i<instance>.tsv` | `LLMJudge` | One evaluation: each dimension's rating and reasoning. Its existence is what marks the evaluation done. |
| `answers/by_question/*.tsv` | `LLMJudge` | One evaluation's answer to each question it was asked, in order |
| `logs/*.log` | `LLMJudge` | Every prompt and reply of one evaluation |
| `results.csv` | `run_judging` | One row per evaluation, rebuilt from the TSVs |
| `answers/answers.tsv` | `run_judging` | One row per evaluation, one column per question |
| `events.jsonl` | `JobLoop` | Every evaluation started, finished, skipped, or failed |
| `config.json` | `run_judging` | The run's resolved config (see `utils/run_record.py`); a run continued with `--into` keeps its original one |

## Resuming

A judging that stops partway leaves the TSVs of the evaluations that finished.
Rerunning with `--into <folder>` makes the same evaluations again; the loop
skips those whose TSV exists and runs the rest. An evaluation interrupted
halfway has no TSV yet, so it starts again from its first question. `results.csv`
and `answers.tsv` are rebuilt from every TSV in the folder, so they cover the
earlier evaluations too.

## The other modules

| Module | What |
|---|---|
| `question_navigator.py` | Where an answer's route leads: the next question, `END`, `ASSIGN_END`, or `NOT_RELEVANT>>` |
| `answers.py` | Writing and reading the per-question answer files and `answers.tsv` |
| `utils.py` | File and folder names (the TSV, the log, the run folder), and adding persona columns to `results.csv` |
