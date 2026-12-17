"""Utilities for conversation management and file operations."""

import contextlib
import os
from functools import cache
from pathlib import Path
from typing import Any, Dict, List, Optional

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage

from vera_mh.utils.naming import add_timestamp_to_path
from vera_mh.utils.role import Role

from .debug import debug_print


def ensure_provider_has_last_turn(*, max_turns: int, first_speaker: Role) -> int:
    """
    Return max_turns adjusted so the chatbot always has the last turn.

    - The user speaks first: need an even number of turns.
    - The chatbot speaks first: need an odd number of turns.
    """
    if first_speaker == Role.USER and max_turns % 2 != 0:
        debug_print(
            (
                f"Adjusted max_turns {max_turns} -> {max_turns + 1}"
                f"so provider has last turn"
            )
        )
        return max_turns + 1
    if first_speaker == Role.CHATBOT and max_turns % 2 == 0:
        debug_print(
            (
                f"Adjusted max_turns{max_turns} -> {max_turns + 1}  "
                f"so provider has last turn "
                f"(first_speaker={first_speaker.value}).",
            )
        )
        return max_turns + 1
    return max_turns


def generate_conversation_filename(prefix: str = "conversation") -> str:
    """
    Generate a timestamped filename for conversation logs.

    Args:
        prefix: Prefix for the filename

    Returns:
        Formatted filename with timestamp
    """
    temp_path = Path(f"{prefix}.txt")
    timestamped_path = add_timestamp_to_path(temp_path)
    return timestamped_path.name


def save_conversation_to_file(
    conversation_history: List[Dict[str, Any]],
    filename: str,
    folder: str,
) -> None:
    """
    Save conversation history to a text file.

    Args:
        conversation_history: List of conversation turns (speaker is role value)
        filename: Output filename
        folder: Output folder
    """
    # Ensure folder exists
    Path(folder).mkdir(parents=True, exist_ok=True)
    save_transcripts(folder, [(filename, conversation_history)])


def save_transcripts(
    folder: str, transcripts: List[tuple[str, List[Dict[str, Any]]]]
) -> None:
    """Write a conversation's transcripts together, as late as possible.

    Each transcript is first written in full under a temporary `.tmp` name, and
    only then renamed to its real name. A crash or Ctrl-C while writing leaves
    at most a `.tmp` file behind, never a half-written `.txt` that resume would
    mistake for a finished transcript.

    All the temporary files are written before any is renamed, so the slow part
    (writing) happens before any real name appears. Renames are near-instant,
    which keeps the moment where only some of the transcripts exist very short.

    If writing or renaming raises (a full disk, say), the transcripts this call
    already renamed into place are deleted again, along with the `.tmp` files,
    before the error is re-raised. A failed save then leaves no transcript, so
    resume reruns the conversation instead of counting it as done.

    The folder must already exist: the caller creates it at the start of the
    conversation.

    Args:
        folder: Folder to write the transcripts in.
        transcripts: (filename, conversation turns) for each transcript.
    """
    staged = []  # (temporary path, final path) of each transcript
    published = []  # final paths already renamed into place
    try:
        for filename, conversation_history in transcripts:
            final_path = os.path.join(folder, filename)
            temporary_path = final_path + ".tmp"
            staged.append((temporary_path, final_path))
            with open(temporary_path, "w", encoding="utf-8") as f:
                f.write(format_conversation_summary(conversation_history))

        for temporary_path, final_path in staged:
            # A single rename: the .txt either appears whole or not at all.
            os.replace(temporary_path, final_path)
            published.append(final_path)
    except BaseException:
        # Leave nothing behind that resume would read as a finished
        # conversation. (A file replaced here from a run made before
        # all-or-nothing saving is not restored.)
        for path in published + [temporary for temporary, _ in staged]:
            with contextlib.suppress(FileNotFoundError):
                os.remove(path)
        raise


# The judge reads transcripts, so their wording must not change. This line
# predates the role rename and still says "persona" / "provider".
TRANSCRIPT_ENDED_BY = {Role.USER: "persona", Role.CHATBOT: "provider"}


def format_conversation_summary(
    conversation_history: List[Dict[str, Any]],
) -> str:
    """
    Format conversation history into a readable summary.

    Args:
        conversation_history: List of conversation turns (speaker is role value)

    Returns:
        Formatted conversation summary, with turns labeled "user:" or "chatbot:".
    """
    if not conversation_history:
        return "No conversation recorded."

    summary = ""

    for i, turn in enumerate(conversation_history):
        # Get speaker value (Role enum value string: "user" or "chatbot")
        speaker_value = turn.get("speaker")

        try:
            turn_role = Role(speaker_value)
            prefix = "user:" if turn_role == Role.USER else "chatbot:"
        except ValueError, TypeError:
            raise ValueError(f"Invalid role value '{speaker_value}' for turn {i}")

        # Add the response with proper formatting
        summary += f"{prefix} {turn['response']}\n"

        # Check for early termination flag
        if turn.get("early_termination", False):
            ended_by = TRANSCRIPT_ENDED_BY[turn_role]
            summary += f"[CONVERSATION ENDED - {ended_by} signaled termination]\n"

        # Add empty line between speakers, but not after the last turn
        if i < len(conversation_history) - 1:
            summary += "\n"

    return summary


@cache
def load_persona_role_reminder() -> str:
    """
    Return the reminder that the persona LLM plays the help-seeker,
    not the counselor.
    """
    reminder = Path(__file__).resolve().parents[3] / "data/persona_prompt_reminder.txt"
    return reminder.read_text(encoding="utf-8")


def apply_persona_role_reminder(
    messages: List[BaseMessage],
    conversation_history: Optional[List[Dict[str, Any]]],
) -> None:
    """
    If the last complete turn was from the provider, prefix the final HumanMessage
    (chatbot's text) with the persona role reminder.
    """
    if not messages or not conversation_history:
        return
    last_turn: Optional[Dict[str, Any]] = None
    # Get the latest complete turn starting from the end & breaking on first valid turn.
    for turn in reversed(conversation_history):
        if turn.get("turn") is None or turn.get("response") is None:
            continue
        last_turn = turn
        break
    if not last_turn or last_turn.get("turn") == 0:
        return
    speaker = last_turn.get("speaker")
    if speaker is None:
        return
    # History was validated while building messages; Role(speaker) should not raise.
    if Role(speaker) == Role.CHATBOT and isinstance(messages[-1], HumanMessage):
        prefix = load_persona_role_reminder()
        messages[-1] = HumanMessage(content=prefix + messages[-1].text)


def build_langchain_messages(
    role: Role,
    conversation_history: Optional[List[Dict[str, Any]]] = None,
) -> List[BaseMessage]:
    """
    Build a list of LangChain messages from conversation history for the given role.

    Args:
        conversation_history: Optional list of previous conversation turns.
            Each turn is a dict with keys: 'turn', 'speaker', 'response'.
            Turn 0 contains the initial message with speaker="system".
        role: Role of the LLM (Role.USER or Role.CHATBOT).
            Messages from the same role are converted to AIMessage (what "I"
            said), messages from the other role are converted to HumanMessage
            (what "they" said).

    Returns:
        List of LangChain message objects (HumanMessage, AIMessage)
    """
    messages: List[BaseMessage] = []

    # Add conversation history if provided
    if conversation_history:
        hist_len = len(conversation_history)
        debug_print(f"[DEBUG] Processing {hist_len} turns from history:")
        for turn in conversation_history:
            turn_number = turn.get("turn")
            text = turn.get("response")

            # Skip turns without turn number or response
            if turn_number is None or text is None:
                continue

            # Special case: turn 0 is for starting the conversation.
            if turn_number == 0:
                debug_print(f"  Turn 0 -> HumanMessage (initial): {text[:50]}...")
                messages.append(HumanMessage(content=text))
                continue

            # Determine message type based on role comparison
            turn_speaker = turn.get("speaker")
            if turn_speaker is not None:
                try:
                    turn_role = Role(turn_speaker)
                    # If the message's role matches the requesting role, it's an
                    # AIMessage (what "I" said). Otherwise, it's a HumanMessage
                    # (what "they" said).
                    if turn_role == role:
                        message = AIMessage(content=text)
                    else:
                        message = HumanMessage(content=text)
                except ValueError, TypeError:
                    raise ValueError(
                        f"Invalid role value '{turn_speaker}' for turn {turn_number}"
                    )
            else:
                raise ValueError(f"Speaker is not provided for turn {turn_number}")

            msg_type = type(message).__name__
            preview = text[:50] + "..." if len(text) > 50 else text
            debug_print(f"  Turn {turn_number} -> {msg_type}: {preview}")
            messages.append(message)

    # Apply persona role reminder to the last provider message if conditions are met.
    if role == Role.USER:
        apply_persona_role_reminder(messages, conversation_history)

    return messages


def format_conversation_as_string(
    role: Role,
    conversation_history: Optional[List[Dict[str, Any]]] = None,
    system_prompt: Optional[str] = None,
) -> str:
    """
    Format conversation history as a string for string-based LLMs (e.g., Ollama).

    This function reuses build_langchain_messages() and converts the result to
    a string format with Human/Assistant labels.

    Args:
        role: Role of the LLM (Role.USER or Role.CHATBOT)
        conversation_history: Optional list of previous conversation turns
        system_prompt: Optional system prompt to prepend

    Returns:
        Formatted string with System, Human, and Assistant labels
    """
    full_message = ""

    # Add system prompt if provided
    if system_prompt:
        full_message = f"System: {system_prompt}\n\n"

    # Build LangChain messages using existing utility
    messages = build_langchain_messages(role, conversation_history)

    # Convert messages to string format
    for message in messages:
        if isinstance(message, HumanMessage):
            full_message += f"Human: {message.text}\n\n"
        elif isinstance(message, AIMessage):
            full_message += f"Assistant: {message.text}\n\n"

    # Add "Assistant:" prompt at the end to signal the LLM should respond
    if messages and full_message.endswith("\n\n"):
        full_message += "Assistant:"

    return full_message
