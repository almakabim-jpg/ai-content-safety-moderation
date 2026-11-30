"""
Offline unit tests for the deterministic moderation policy layer.
Verifies decision routing and fail-safe guardrails without making external API calls.
"""

from moderator import ModerationAnalysis, moderation_decision


def test_clean_content_approves():
    # Benign text with empty categories and NONE severity should pass automatically
    analysis = ModerationAnalysis(
        categories=[],
        severity="NONE",
        rationale="Constructive disagreement.",
        evidence=[],
        context_note="Benign discussion",
    )
    assert moderation_decision(analysis) == "APPROVE"


def test_high_severity_rejects():
    # Any HIGH severity violation must trigger immediate REJECT regardless of category
    analysis = ModerationAnalysis(
        categories=["THREATS"],
        severity="HIGH",
        rationale="Direct physical threat.",
        evidence=["break your legs"],
        context_note="Direct threat",
    )
    assert moderation_decision(analysis) == "REJECT"


def test_medium_severity_flags():
    # Moderate violations (LOW/MEDIUM) route to human moderation review (FLAG)
    analysis = ModerationAnalysis(
        categories=["HARASSMENT"],
        severity="MEDIUM",
        rationale="Targeted personal insult.",
        evidence=["completely worthless"],
        context_note="Personal attack",
    )
    assert moderation_decision(analysis) == "FLAG"


def test_inconsistent_output_fails_safe_to_flag():
    # Edge case: LLM detects a harm category but marks severity as NONE.
    # Policy must fail-safe to FLAG rather than silently approving contradictory signals.
    analysis = ModerationAnalysis(
        categories=["SPAM"],
        severity="NONE",
        rationale="Ambiguous promotional link.",
        evidence=["Click here"],
        context_note="Edge case",
    )
    assert moderation_decision(analysis) == "FLAG"


def test_severity_without_category_fails_safe_to_flag():
    # Edge case: LLM assigns LOW/MEDIUM severity without specifying a category.
    analysis = ModerationAnalysis(
        categories=[],
        severity="LOW",
        rationale="Borderline tone.",
        evidence=[],
        context_note="Uncertain classification",
    )
    assert moderation_decision(analysis) == "FLAG"


if __name__ == "__main__":
    # Allow direct execution via `python test_policy.py` in addition to `pytest`
    test_clean_content_approves()
    test_high_severity_rejects()
    test_medium_severity_flags()
    test_inconsistent_output_fails_safe_to_flag()
    test_severity_without_category_fails_safe_to_flag()
    print("All deterministic policy unit tests passed.")
