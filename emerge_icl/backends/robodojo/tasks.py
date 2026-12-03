"""Public task semantics for RoboDojo tasks; no layout truth, scores or action scripts."""

from __future__ import annotations

TASK_PROCESS = {
    "organize_table": "Place the named desk items at their instructed places, then put the remaining items inside the drawer.",
    "classify_objects_by_language": "Follow this episode's category-to-basket mapping from the instruction for every object.",
    "imitate_sorting_sequence": "Watch and remember the demonstration, then place the corresponding objects in the same order.",
    "arrange_largest_number": "Arrange the digits left to right as the largest number, upright and on their pads.",
    "pack_objects_into_box": "Put every object inside the box, facing the direction the instruction requires.",
    "classify_objects": "Sort all objects by category into the three baskets.",
    "build_tower": "Build the supported tower layers from the wooden blocks and boards.",
    "make_kong": "Wait for the discard, reveal the matching tiles and finish the tile sequence without disturbing other tiles.",
    "fold_clothes": "Fold the sleeves inward, then fold the lower part upward into a neat folded shape.",
    "put_bottles_into_dustbin": "Put every bottle inside the dustbin.",
}


def task_context(task: str) -> dict:
    """Context for one task; arm return is part of success except for make_kong."""
    base = task.removesuffix("_random")
    if base not in TASK_PROCESS:
        return {}
    return dict(process=TASK_PROCESS[base], requires_arm_return=base != "make_kong")
