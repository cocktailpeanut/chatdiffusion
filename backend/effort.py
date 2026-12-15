"""Effort controls work per turn. Creative freedom controls the brief."""
LEVELS = ("fast", "auto", "thinking")
DEFAULT = "auto"


def steps(level, *, lora=None, selection=None, expansion=None, style=None):
    # Preserve the standard schedule for user adapters and spatially constrained edits.
    if level == "fast" and not (lora or selection is not None or expansion or style is not None):
        return 6
    return 12
