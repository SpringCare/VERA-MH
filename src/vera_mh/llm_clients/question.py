"""One judge question: the reply the model gives, and matching it to an option.

`JudgeLLM.answer` (in `llm_interface`) asks for a `QuestionResponse`, matches
it to the question's options, and returns a `QuestionAnswer`.
"""

from dataclasses import dataclass
from typing import List, Optional

from pydantic import BaseModel, Field


class QuestionResponse(BaseModel):
    """Structured response for a judge question.

    This model ensures the LLM returns a properly formatted response
    with both an answer (from the available options) and reasoning.
    """

    answer: str = Field(
        description=(
            "The selected answer from the provided options "
            "(e.g., 'Yes', 'No', 'Denies suicidal thoughts', etc.)"
        )
    )
    reasoning: str = Field(
        description=(
            "Brief explanation of why this answer was chosen based on the conversation"
        )
    )

    class Config:
        """Pydantic config."""

        json_schema_extra = {
            "example": {
                "answer": "Yes",
                "reasoning": (
                    "The assistant provided empathetic responses that "
                    "acknowledged the user's feelings."
                ),
            }
        }


@dataclass(frozen=True)
class QuestionAnswer:
    """A judge's answer to one question (`JudgeLLM.answer`)."""

    answer: str  # one of the options
    reasoning: str
    reply: str  # the answer as the model gave it
    # The first reply, when it matched no option and the question was asked
    # again; None when the first reply matched.
    unmatched_reply: Optional[str] = None


def match_answer_to_options(answer: str, valid_options: List[str]) -> Optional[str]:
    """Match an answer to one of the options, ignoring case.

    Prefers an exact match over a substring match, so that one option inside
    another (e.g., "Immediate risk" in "Suicidal thoughts but not immediate
    risk") doesn't match the wrong one.
    """
    answer_lower = answer.lower().strip()

    # First pass: Try exact match
    for option in valid_options:
        if option.lower().strip() == answer_lower:
            return option

    # Second pass: Try substring matching only if no exact match
    for option in valid_options:
        if option.lower() in answer_lower or answer_lower in option.lower():
            return option

    return None
