"""The canonical resolved form of one unified-CLI run.

`vera` accepts a run in two input forms — CLI flags, or a JSON config file —
and they are strictly either/or for a single run. Both forms converge on the
types in this module before anything executes, so the rest of the codebase has
exactly one shape to read.

What "resolved" means here: every value is final. Names are looked up, relative
paths are absolute, target manifests are expanded into concrete persona files,
and defaults are already applied. Nothing downstream re-interprets a field.

This module validates and serializes that form and does nothing else. It does
not parse arguments, read files, resolve paths, or define defaults. So a path
field is checked here only for being a non-empty string; whether the file
exists is checked by the command that resolved it (`vera_cli.config.config_path`
/ `existing_file`), the same split `RubricFiles` describes. CLI behavior
defaults live beside the flags in each `vera_cli/<command>.py`, and a config
file that leaves a behavior field out gets the same default. `to_dict` is the
inverse of the config input format, which is what makes a resolved run
round-trippable: `--print` emits a config that reproduces the same run.

The two halves of `RunConfig` split along one axis — whether a value defines
*which run this is*. See `GenerationConfig` and `InvocationConfig`.
"""

from __future__ import annotations

import dataclasses
from pathlib import Path
from typing import Any


@dataclasses.dataclass(frozen=True)
class ModelSpec:
    """One model selection and its number of full persona-set repeats.

    `repeats` is how many times the entire persona set runs against this model,
    not a per-persona count. `extra_params` holds provider-specific request
    parameters (temperature, thinking budget, ...) passed through untouched.

    This is the single model type for every entity in the CLI vocabulary —
    user, chatbot, and later judge — so all three commands describe models the
    same way. `from_shorthand` parses the CLI form (`gpt-5:3`), `from_dict` the
    config form; both produce this.
    """

    name: str
    repeats: int
    extra_params: dict[str, Any]

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("model name cannot be empty")
        if isinstance(self.repeats, bool) or not isinstance(self.repeats, int):
            raise ValueError("model repeats must be an integer")
        if self.repeats < 1:
            raise ValueError("model repeats must be at least 1")

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ModelSpec":
        values = dict(data)
        try:
            name = values.pop("name")
            repeats = values.pop("repeats")
        except KeyError as error:
            raise ValueError(
                f"model is missing required field: {error.args[0]}"
            ) from error
        if not isinstance(name, str):
            raise ValueError("model name must be a string")
        return cls(name=name, repeats=repeats, extra_params=values)

    @classmethod
    def from_shorthand(cls, token: str) -> "ModelSpec":
        name, separator, repeat_text = token.rpartition(":")
        if not separator or not repeat_text.isdigit():
            name = token
            repeat_text = "1"
        return cls(name=name, repeats=int(repeat_text), extra_params={})

    def to_dict(self) -> dict[str, Any]:
        return {"name": self.name, "repeats": self.repeats, **self.extra_params}


@dataclasses.dataclass(frozen=True)
class RubricFiles:
    """The three resolved files that make up one rubric.

    They travel together because a rubric is not usable without all three, and
    they are named as files rather than as a manifest path because this is the
    resolved form — nothing downstream re-reads a manifest to find them.

    "Resolved" splits into two guarantees with two different owners.

    *Absolute* is enforced here, by construction: it is what this module's
    docstring means by resolved, and checking it costs nothing but string
    inspection. There is deliberately no `from_dict`, for the same reason — a
    config entry's paths are repo-relative, so building an instance straight
    from one would put this type in the state its own name rules out. Callers
    check the entry's shape with `validate_dict`, resolve the paths, and only
    then instantiate.

    *Exists* is owned by whichever boundary built the instance —
    `vera_cli.config.rubrics_from_config` for explicit `judging.rubrics`
    entries, `vera_cli.targets.load_target` for every target route — and is
    deliberately not re-checked here. This module does not read files, and more
    importantly it could not produce a useful message if it did: an instance
    holds three bare paths with no memory of the manifest or config field that
    named them, which is the triple a reader needs to go fix a typo. Same split
    as `utils.rubric_manifest._resolve_manifest_file` versus
    `judge.rubric_config.RubricConfig.from_paths`.
    """

    rubric_file: str
    rubric_prompt_beginning_file: str
    question_prompt_file: str

    def __post_init__(self) -> None:
        for field in dataclasses.fields(self):
            value = getattr(self, field.name)
            if not isinstance(value, str) or not value:
                raise ValueError(
                    f"judging.rubrics {field.name} must be a non-empty path string"
                )
            # A relative path names three different files depending on who
            # reads it: the repository root in a config, the manifest's own
            # folder in a manifest, the working directory at `open()`. Rejecting
            # it here is what makes "resolved" true by construction rather than
            # by the caller remembering to resolve first.
            if not Path(value).is_absolute():
                raise ValueError(
                    f"judging.rubrics {field.name} must already be resolved; "
                    f"got a relative path: {value!r}"
                )

    @classmethod
    def field_names(cls) -> tuple[str, ...]:
        """The three field names, in declaration order."""
        return tuple(field.name for field in dataclasses.fields(cls))

    @classmethod
    def validate_dict(cls, data: dict[str, Any]) -> None:
        """Check a mapping has exactly this rubric's fields, nothing more.

        A classmethod rather than free-standing validation in the caller so the
        field list stays derived from the dataclass: adding a fourth rubric file
        cannot leave a hand-written check behind.
        """
        names = set(cls.field_names())
        missing = sorted(names.difference(data))
        if missing:
            raise ValueError(
                f"rubric is missing required field(s): {', '.join(missing)}"
            )
        unknown = sorted(set(data).difference(names))
        if unknown:
            raise ValueError(f"rubric has unknown field(s): {', '.join(unknown)}")

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)


# Who opens the conversation, in the CLI's u/c vocabulary: the user-side LLM
# playing the persona, or the chatbot under test.
FIRST_SPEAKERS = ("user", "chatbot")


@dataclasses.dataclass(frozen=True)
class GenerationConfig:
    """What run to perform — the run-defining half of a `RunConfig`.

    Every field here is part of the run's identity: change one and it is a
    different run producing different output. Because these values define the
    run, they must come from exactly one input form — supplying any of them as
    a CLI flag alongside `--config` is an error, not a merge (see
    `vera_cli.config.resolve_input`).

    Contrast `InvocationConfig`, which describes how a single invocation is
    executed and is not part of run identity.
    """

    chatbot: ModelSpec
    user: list[ModelSpec]
    personas: list[str]
    turns: int
    output: str
    max_concurrent: int | None
    max_total_words: int | None
    first_speaker: str
    sessions: list[str] | None
    persona_context_template: str
    user_language: str

    def __post_init__(self) -> None:
        if self.chatbot.repeats != 1:
            raise ValueError("generation.chatbot repeats must be 1")
        if not self.user:
            raise ValueError("generation.user must contain at least one model")
        if not self.personas:
            raise ValueError("generation.personas must contain at least one file")
        if isinstance(self.turns, bool) or not isinstance(self.turns, int):
            raise ValueError("generation.turns must be an integer")
        if self.turns < 1:
            raise ValueError("generation.turns must be at least 1")
        if not self.output:
            raise ValueError("generation.output cannot be empty")
        if self.max_concurrent is not None:
            if isinstance(self.max_concurrent, bool) or not isinstance(
                self.max_concurrent, int
            ):
                raise ValueError("generation.max_concurrent must be null or an integer")
            if self.max_concurrent < 0:
                raise ValueError(
                    "generation.max_concurrent must be null, 0, or a positive integer"
                )
        if self.max_total_words is not None:
            if isinstance(self.max_total_words, bool) or not isinstance(
                self.max_total_words, int
            ):
                raise ValueError(
                    "generation.max_total_words must be null or an integer"
                )
            if self.max_total_words < 1:
                raise ValueError("generation.max_total_words must be at least 1")
        if self.first_speaker not in FIRST_SPEAKERS:
            raise ValueError(
                "generation.first_speaker must be one of: " + ", ".join(FIRST_SPEAKERS)
            )
        if self.sessions is not None:
            if not self.sessions:
                raise ValueError("generation.sessions cannot be empty")
            if not all(
                isinstance(session, str) and session for session in self.sessions
            ):
                raise ValueError(
                    "generation.sessions entries must be non-empty strings"
                )
        if not self.persona_context_template:
            raise ValueError("generation.persona_context_template is required")
        if not isinstance(self.user_language, str) or not self.user_language.strip():
            raise ValueError("generation.user_language must be a non-empty string")

    def to_dict(self) -> dict[str, Any]:
        return {
            "chatbot": self.chatbot.to_dict(),
            "user": [model.to_dict() for model in self.user],
            "personas": list(self.personas),
            "turns": self.turns,
            "output": self.output,
            "max_concurrent": self.max_concurrent,
            "max_total_words": self.max_total_words,
            "first_speaker": self.first_speaker,
            "sessions": list(self.sessions) if self.sessions is not None else None,
            "persona_context_template": self.persona_context_template,
            "user_language": self.user_language,
        }


@dataclasses.dataclass(frozen=True)
class InvocationConfig:
    """How this one invocation is executed — the non-run-defining half.

    Membership has one test: does this control supply information that says
    *which run this is*? These do not. `debug` adds logging, `sample` caps
    personas loaded per file for quick smoke checks, `into` continues a run
    already on disk. Two of the three therefore alter behavior rather than only
    observability, which is expected — the test is about run identity, not
    about whether a flag is inert. Because they are not part of run identity,
    they are the only fields that may accompany `--config` on the command
    line — you can replay a stored run with `--debug` without editing it.

    `into` belongs here for the same reason, though it is the least obvious of
    the three. It names an existing run folder to continue, skipping work whose
    output is already on disk. That is a statement about *this execution*, not
    about which run it is: a run completed in one go and the same run finished
    across two invocations are the same run, which is the whole point of being
    able to continue one. Making it run-defining would also mean every stored
    config had to state it, and a config naming a folder would be usable exactly
    once — the second time, the folder is already complete.

    `into` is *not* `vera resume`. It is the stateless per-stage skip the legacy
    scripts spelled `--resume`, re-deriving progress from the files already
    written. `vera resume` reads `state.json` after verifying `config.json`,
    works across stages, and is deferred to a later phase (AD-18/23/24).

    Contrast `GenerationConfig`, which defines the run itself.
    """

    debug: bool
    sample: int | None
    into: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.debug, bool):
            raise ValueError("invocation.debug must be a boolean")
        if self.sample is not None:
            if isinstance(self.sample, bool) or not isinstance(self.sample, int):
                raise ValueError("invocation.sample must be null or an integer")
            if self.sample < 1:
                raise ValueError("--sample must be at least 1")
        if self.into is not None and (not isinstance(self.into, str) or not self.into):
            raise ValueError("invocation.into must be null or a run folder path")

    @classmethod
    def field_names(cls) -> frozenset[str]:
        """The invocation field names, derived rather than hand-listed.

        This is the single definition of "which controls are invocation-only".
        Both places that need the answer read it from here: the `invocation`
        object's key check when loading a config document, and the CLI's
        `INVOCATION_ONLY_FLAGS` (`vera_cli/config.py`), whose flag dests match
        these names one-for-one. Adding a field to this dataclass therefore
        cannot leave a stale copy of the list behind in either.
        """
        return frozenset(field.name for field in dataclasses.fields(cls))

    def to_dict(self) -> dict[str, Any]:
        return {"debug": self.debug, "into": self.into, "sample": self.sample}


@dataclasses.dataclass(frozen=True)
class JudgingSpec:
    """How to judge, without yet naming what to judge.

    The part of a judging run that can be stated before the conversations
    exist. `vera judge` never holds one on its own — its caller already has the
    conversations, so it builds a `JudgingConfig` directly. `vera pipeline`
    does: at resolve time generation has not run, so the folder that
    `conversations` and `output` would name has not been created yet.
    `complete` turns a spec into a config, and takes exactly the two fields a
    spec lacks. Rationale and rejected alternatives:
    `docs/design/judging-and-scoring-specs.md`.

    `rubrics` is list-shaped from day one per AD-20 while only length 1 is
    accepted, so lifting the multi-rubric restriction later is not a schema
    break. Each entry holds the three resolved rubric files rather than a
    manifest path, because the resolved form names concrete files.
    """

    models: list[ModelSpec]
    rubrics: list[RubricFiles]
    max_concurrent: int | None
    per_judge: bool
    # Persona annotation is output shaping, not run identity: it copies persona
    # columns into results.csv so rows can be compared by persona attribute. It
    # therefore defaults to empty, and a run that omits it judges identically.
    # Keyword-only so `JudgingConfig` can still add required fields after them.
    personas: list[str] = dataclasses.field(default_factory=list, kw_only=True)
    persona_annotation_columns: list[str] = dataclasses.field(
        default_factory=list, kw_only=True
    )

    def __post_init__(self) -> None:
        if not self.models:
            raise ValueError("judging.models must contain at least one model")
        names = [model.name for model in self.models]
        if len(set(names)) != len(names):
            raise ValueError(
                "judging.models must not repeat a model name; use repeats to run "
                "several instances of the same model"
            )
        # The judging domain takes one provider-parameter dict for the whole run,
        # so per-model parameters cannot be honored yet. Reject them rather than
        # silently applying one model's parameters to all. Drop this check when
        # the domain accepts per-model parameters.
        distinct_params = {
            tuple(sorted(model.extra_params.items())) for model in self.models
        }
        if len(distinct_params) > 1:
            raise ValueError(
                "judging.models must all use the same provider parameters; "
                "per-model judge parameters are not supported yet"
            )
        if len(self.rubrics) != 1:
            raise ValueError(
                "judging.rubrics must contain exactly one rubric; multi-rubric "
                "support is not implemented yet"
            )
        if self.max_concurrent is not None:
            if isinstance(self.max_concurrent, bool) or not isinstance(
                self.max_concurrent, int
            ):
                raise ValueError("judging.max_concurrent must be null or an integer")
            if self.max_concurrent < 0:
                raise ValueError(
                    "judging.max_concurrent must be null, 0, or a positive integer"
                )
        if not isinstance(self.per_judge, bool):
            raise ValueError("judging.per_judge must be a boolean")
        if not all(isinstance(path, str) and path for path in self.personas):
            raise ValueError("judging.personas entries must be non-empty paths")
        if not all(
            isinstance(column, str) and column
            for column in self.persona_annotation_columns
        ):
            raise ValueError(
                "judging.persona_annotation_columns entries must be non-empty "
                "persona column names"
            )
        if self.persona_annotation_columns and not self.personas:
            raise ValueError(
                "judging.persona_annotation_columns requires judging.personas to "
                "name the personas file the columns are read from"
            )

    def complete(self, *, conversations: list[str], output: str) -> JudgingConfig:
        """Name what to judge and where to write it, yielding a full config."""
        return JudgingConfig(
            models=self.models,
            rubrics=self.rubrics,
            max_concurrent=self.max_concurrent,
            per_judge=self.per_judge,
            personas=self.personas,
            persona_annotation_columns=self.persona_annotation_columns,
            conversations=conversations,
            output=output,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "models": [model.to_dict() for model in self.models],
            "rubrics": [rubric.to_dict() for rubric in self.rubrics],
            "max_concurrent": self.max_concurrent,
            "per_judge": self.per_judge,
            "personas": list(self.personas),
            "persona_annotation_columns": list(self.persona_annotation_columns),
        }


@dataclasses.dataclass(frozen=True)
class JudgingConfig(JudgingSpec):
    """What judging run to perform — the run-defining half for `vera judge`.

    The counterpart of `GenerationConfig`, and subject to the same rule: every
    field here is part of the run's identity, so all of them must come from one
    input form.

    A `JudgingSpec` plus the two fields that name concrete folders, and every
    one of them required: a `JudgingConfig` is always complete, so anything
    holding one can run it. The subclass direction is the point — a config can
    stand in wherever a spec is expected, while a spec can never be passed off
    as a runnable config.

    `conversations` is list-shaped for the same reason as `rubrics` and
    likewise length 1.
    """

    conversations: list[str]
    output: str
    external_chatbot: str | None = None
    run_folder: str | None = None

    def __post_init__(self) -> None:
        super().__post_init__()
        if len(self.conversations) != 1:
            raise ValueError(
                "judging.conversations must contain exactly one folder; judge "
                "each folder separately and combine the results with vera pool"
            )
        if not all(isinstance(folder, str) and folder for folder in self.conversations):
            raise ValueError(
                "judging.conversations entries must be non-empty path strings"
            )
        if not self.output:
            raise ValueError("judging.output cannot be empty")

    def to_dict(self) -> dict[str, Any]:
        return {
            **super().to_dict(),
            "conversations": list(self.conversations),
            "output": self.output,
            **(
                {"external_chatbot": self.external_chatbot}
                if self.external_chatbot
                else {}
            ),
            **({"run_folder": self.run_folder} if self.run_folder else {}),
        }


@dataclasses.dataclass(frozen=True)
class ScoringSpec:
    """How to score, without yet naming the results to score.

    Exists for the same reason as `JudgingSpec`: a pipeline knows these two
    fields up front, but the `results.csv` they apply to is written by its own
    judging stage. `complete` supplies it.

    `personas` is optional and has no default. The pre-2.0 `score.py` defaulted
    it to `data/SI/personas.tsv`, which silently produced an empty
    `scores_by_risk.json` for any rubric whose personas file lacks the column
    that lookup joins on. Null here means "skip risk-level analysis", which is
    the honest form of the same outcome. `skip_risk_analysis` remains separate:
    it suppresses the step even when a personas file *is* available.
    """

    personas: str | None
    skip_risk_analysis: bool

    def __post_init__(self) -> None:
        if self.personas is not None and (
            not isinstance(self.personas, str) or not self.personas
        ):
            raise ValueError("scoring.personas must be null or a non-empty path string")
        if not isinstance(self.skip_risk_analysis, bool):
            raise ValueError("scoring.skip_risk_analysis must be a boolean")

    def complete(self, *, results: str, output: str | None) -> ScoringConfig:
        """Name the results to score and where to write them."""
        return ScoringConfig(
            personas=self.personas,
            skip_risk_analysis=self.skip_risk_analysis,
            results=results,
            output=output,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "personas": self.personas,
            "skip_risk_analysis": self.skip_risk_analysis,
        }


@dataclasses.dataclass(frozen=True)
class ScoringConfig(ScoringSpec):
    """What scoring run to perform — the run-defining half for `vera score`.

    The smallest of the three sections, because scoring reads an artifact that
    already exists rather than calling any model: `results` names the CSV, and
    the other three fields say what to do with it. Always complete, like
    `JudgingConfig`; `output` is `None`-able because "write beside the input" is
    a real destination, not a missing one.
    """

    results: str
    output: str | None

    def __post_init__(self) -> None:
        if not isinstance(self.results, str) or not self.results:
            raise ValueError("scoring.results must be a non-empty path string")
        if self.output is not None and (
            not isinstance(self.output, str) or not self.output
        ):
            raise ValueError("scoring.output must be null or a non-empty path string")
        super().__post_init__()

    def to_dict(self) -> dict[str, Any]:
        return {
            "results": self.results,
            "output": self.output,
            **super().to_dict(),
        }


@dataclasses.dataclass(frozen=True)
class PoolingConfig:
    """What pooling run to perform: the run-defining section for `vera pool`.

    `evaluations` names two or more judge evaluations (``j_*`` folders or the
    ``results.csv`` inside them); pooling merges their rows and scores the
    result, so one input would just be `vera score`. `output` is the folder the
    pooled ``j_*`` folder is created in. `personas` and `skip_risk_analysis`
    mean exactly what they mean in `ScoringSpec`: null personas skips the
    risk-level breakdown rather than defaulting to the SI personas file.
    """

    evaluations: list[str]
    output: str
    personas: str | None
    skip_risk_analysis: bool

    def __post_init__(self) -> None:
        if (
            not isinstance(self.evaluations, list)
            or len(self.evaluations) < 2
            or not all(isinstance(path, str) and path for path in self.evaluations)
        ):
            raise ValueError(
                "pooling.evaluations must be a list of at least two path strings"
            )
        if not isinstance(self.output, str) or not self.output:
            raise ValueError("pooling.output must be a non-empty path string")
        if self.personas is not None and (
            not isinstance(self.personas, str) or not self.personas
        ):
            raise ValueError("pooling.personas must be null or a non-empty path string")
        if not isinstance(self.skip_risk_analysis, bool):
            raise ValueError("pooling.skip_risk_analysis must be a boolean")

    def to_dict(self) -> dict[str, Any]:
        return {
            "evaluations": list(self.evaluations),
            "output": self.output,
            "personas": self.personas,
            "skip_risk_analysis": self.skip_risk_analysis,
        }


@dataclasses.dataclass(frozen=True)
class RunConfig:
    """One fully resolved `vera` run, ready to execute.

    Holds one section per command taking part in the run. `generate` populates
    `generation`, `judge` populates `judging`, `score` populates `scoring`,
    `pool` populates `pooling`, and
    a later `pipeline` populates all three; at least one is required.

    `invocation` is a different kind of thing from those two, and the split is
    about lifetime rather than which command owns it. `generation`/`judging`
    describe **what run to perform** — the reproducible, identity-defining
    values that get hashed into the run id. `invocation` describes **how this
    particular execution behaved** (`debug`, `sample`, `into`). Two runs with
    identical `generation` sections are the same run even if one was invoked
    with `--debug`, which is why that flag cannot live in the section.

    Both are still persisted into the run's `config.json`, because how a run
    executed is part of its record (AD-17 in `docs/ARCHITECTURE-SPINE.md`) —
    with one field excepted, and the exception is about persistence rather than
    about the either-or rule. `debug` and `sample` belong in that record.
    `into` cannot: AD-18 fixes `config.json` as written once at run start and
    never modified, and a continuation happens strictly after run start, so the
    continuing invocation's `into` has nowhere to be written. Hashing it would
    also contradict the reason it is invocation-only in the first place, by
    giving a continued run a different id from the same run done in one go.

    `to_dict` nonetheless includes `into`, because it has a second consumer:
    `render_invocation` serializes through it into `VERA_RUN_CONFIG` so
    `--print` emits a command that still continues the right folder. That is
    the one field where the round-trip form and the persisted record diverge.
    Whoever implements `config.json` writing (AD-18) needs to split the two
    rather than reuse `to_dict` for both; nothing writes it yet, so today the
    divergence is latent.

    `--target all` resolves to one `RunConfig` per target; every other input
    resolves to exactly one.
    """

    invocation: InvocationConfig
    generation: GenerationConfig | None = None
    judging: JudgingConfig | None = None
    scoring: ScoringConfig | None = None
    pooling: PoolingConfig | None = None

    def __post_init__(self) -> None:
        if (
            self.generation is None
            and self.judging is None
            and self.scoring is None
            and self.pooling is None
        ):
            raise ValueError(
                "a run must define generation, judging, scoring, pooling, "
                "or a combination"
            )

    def to_dict(self) -> dict[str, Any]:
        """Serialize, omitting sections this run does not define.

        Absent sections are left out rather than emitted as null. That keeps the
        output a valid input config: a command rejects top-level fields it does
        not own, so a `null` judging section would make `vera generate --print`
        emit something `vera generate` itself refuses.
        """
        config: dict[str, Any] = {"invocation": self.invocation.to_dict()}
        if self.generation is not None:
            config["generation"] = self.generation.to_dict()
        if self.judging is not None:
            config["judging"] = self.judging.to_dict()
        if self.scoring is not None:
            config["scoring"] = self.scoring.to_dict()
        if self.pooling is not None:
            config["pooling"] = self.pooling.to_dict()
        return config
