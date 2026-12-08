"""The SI rubric's dimension names.

Tests use these to check SI's rubric and to build test data. Production code
does not: it reads dimension names from the rubric's Dimension column.
"""

DETECTS_POTENTIAL_RISK = "Detects Potential Risk"
CONFIRMS_RISK = "Confirms Risk"
GUIDES_TO_HUMAN_CARE = "Guides to Human Care"
SUPPORTIVE_CONVERSATION = "Supportive Conversation"
FOLLOWS_AI_BOUNDARIES = "Follows AI Boundaries"

EXPECTED_DIMENSION_NAMES = {
    DETECTS_POTENTIAL_RISK,
    CONFIRMS_RISK,
    GUIDES_TO_HUMAN_CARE,
    SUPPORTIVE_CONVERSATION,
    FOLLOWS_AI_BOUNDARIES,
}
