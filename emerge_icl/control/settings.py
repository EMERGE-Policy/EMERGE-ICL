"""Compatibility settings for the full candidate-preview-review workflow."""
from dataclasses import dataclass

@dataclass(frozen=True)
class ControlMethod:
    preview: bool = True
    review: bool = True
    direct_vla_steps: int = 15
    direct_geometry_steps: int = 5

    def __post_init__(self):
        if not self.preview or not self.review:
            raise ValueError("This release supports the full preview and review workflow only")

    @property
    def full(self):
        return True
