"""Review fields and execution-override conditions shared by both backends."""

LAST_ACTION_OUTCOMES = ("not_started", "progressing", "failed", "unclear", "recovered")
CANDIDATE_FIT_STATES = ("on_track", "off_track", "unclear")
_REVIEW_TEXT = ("last_chunk_evidence", "needed_next", "action_next", "action_fit_evidence")

class ActionRejected(ValueError):
    """The action was rejected before execution."""


def require_action(condition: bool, message: str) -> None:
    if not condition:
        raise ActionRejected(message)


def validate_step_count(params: dict, key: str, cap: int) -> int:
    steps = params.get(key)
    require_action(type(steps) is int and 1 <= steps <= cap, f"{key} must be an integer in 1..{cap}")
    return steps


def validate_review(params: dict, step: int, *, candidate_is_vla: bool = True) -> bool:
    """Require the same candidate assessment for VLA and geometry; return VLA override permission."""
    review = params.get("review")
    require_action(isinstance(review, dict), "review is required")
    progress = review.get("progress")
    require_action(isinstance(progress, dict), "review.progress is required")
    for key in ("done", "todo"):
        items = progress.get(key)
        require_action(isinstance(items, list) and all(isinstance(i, str) and i.strip() for i in items),
               f"review.progress.{key} must be a list of subgoals")
    require_action(isinstance(progress.get("current"), str) and bool(progress["current"].strip()),
           "review.progress.current is required")
    for key in _REVIEW_TEXT:
        require_action(isinstance(review.get(key), str) and bool(review[key].strip()), f"review.{key} is required")
    outcome, fit = review.get("last_chunk"), review.get("action_fit")
    require_action(outcome in LAST_ACTION_OUTCOMES, f"review.last_chunk must be one of {LAST_ACTION_OUTCOMES}")
    require_action(fit in CANDIDATE_FIT_STATES, f"review.action_fit must be one of {CANDIDATE_FIT_STATES}")
    require_action((step == 0) == (outcome == "not_started"), "review.last_chunk is not_started exactly at step 0")
    return not candidate_is_vla or outcome == "failed" or fit == "off_track"



# Existing control integrations retain their import names.
check_review = validate_review
_check = require_action
_steps = validate_step_count
CHUNK_OUTCOMES = LAST_ACTION_OUTCOMES
PREVIEW_FIT = CANDIDATE_FIT_STATES
