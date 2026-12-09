# Generation

`vera generate` simulates conversations between a user model playing a persona
and the chatbot under test. A persona comes from the target's persona files.
See the [CLI reference](../../../docs/cli.md#vera-generate) for inputs and flags.

## Call chain

```text
vera generate
  → run_generation()
  → run_generation_for_user_model()
  → JobLoop
  → Conversation.run()
  → ConversationSimulator
  → user and chatbot LLM clients
```

1. The CLI resolves the target, inputs, model settings, and flags into a
   `GenerationConfig`. [`run_generation()`](run.py) creates or reopens one run
   folder per user model and builds a `GenerationRunConfig` for each folder.
2. `run_generation_for_user_model()` loads the personas and submits jobs to the
   [`JobLoop`](../workers/loop.py). The loop runs a [`Conversation`](conversation.py) job
   for every selected persona and repeat. The user-model folders run in
   sequence, with `--max-concurrent` limiting conversations within each folder.
   All jobs in a run receive the same resolved transcript directory.
3. `Conversation.run()` creates one user client and one chatbot client. The
   chatbot can prepend or reorder sessions through `prepare_sessions()`.
   [`ConversationSimulator`](conversation_simulator.py) runs the turns for
   each session, and `Conversation.run()` writes the transcript before moving
   to the next session and cleans up both clients when it exits.

A job covers the whole conversation so its sessions can share one chatbot
client. For example, `EndpointLLM` keeps a `conversation_id` on the client and
uses it to continue the same server-side history. Separate session jobs would
need to save that ID and restore it in the next job. See [decision 1 in the job
loop design](../../../docs/design/job-loop.md#decisions-from-review).

## Generation data types

| Type | What it represents |
|---|---|
| [`GenerationConfig`](../utils/config_schema.py) | The resolved request for the generation command, including all selected user models. |
| [`ModelSpec`](../utils/config_schema.py) | A model ID, repeat count, and provider settings. |
| [`GenerationRunConfig`](run.py) | The internal inputs for one folder, including the selected user model, the chatbot, the persona file, and whether to resume. The saved `config.json` uses the command's config schema. |
| [`Conversation`](conversation.py) | A job for one persona and repeat, with the settings needed to run all its sessions. |
| [`ConversationTurn`](conversation_turn.py) | One speaker's input and response, plus logging and termination data. |
| [`SavedTranscript` and `ResumeState`](transcripts.py) | The persona, repeat, and session parsed from a filename, and the saved runs and sessions used for resume checks. |

## Output files

Each user model gets a run folder under the configured output directory. The
folder name identifies the user model, chatbot model, turn limit, repeat count,
and start time.

| Path relative to the run folder | Contents |
|---|---|
| `config.json` and `config.json.sha256` | Resolved config, input checksums, provenance, and a config checksum. The record names the user model for this folder. |
| `conversations/*.txt` | One transcript per completed session. A transcript name includes a random tag, persona name, user model, and repeat number. Multi-session transcripts also include the session index and type. |
| `conversations/logs/*.log` | Per-session diagnostics, including failures that occur after the log is opened. |
| `events.jsonl` | Job start, completion, skip, failure, and stage totals. Each line is a JSON event. |

Older flat runs can keep transcripts directly in the run folder and logs in
its `logs/` directory.

## Continue a run

Use [`vera generate --into <run-folder>`](../../../docs/cli.md#continuing-an-interrupted-run---into)
with the same generation settings. The invocation preserves the existing run
record and appends to `events.jsonl`.

When generation fails during a session, earlier sessions' transcripts stay on
disk. The failed session leaves a diagnostic log if it reached session logging,
and its `job_failed` event records the error in `events.jsonl`. On `--into`, a
multi-session conversation skips the sessions already on disk. A single-session
conversation that failed starts again from its first turn.

- On resume, each conversation checks saved transcript filenames for its
  persona and repeat. The loop skips conversations that already have all their
  configured sessions. A legacy transcript with no session suffix counts as a
  complete conversation.
- The completion check uses the configured session list. Within an unfinished
  conversation, generation uses the chatbot's prepared list and skips sessions
  whose transcripts are already present.
- A resumed conversation creates new clients. If the chatbot keeps history
  server-side, the remaining sessions start with a new history. The
  [roadmap](../../../docs/roadmap.md#generation-on-the-job-loop) tracks restoring
  that history and reconciling the configured and prepared session lists.
