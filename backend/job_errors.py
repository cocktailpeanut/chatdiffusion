"""Stable failure codes and retry options for the local job API."""

import math
import sys
from pathlib import Path


class InferenceError(RuntimeError):
    def __init__(self, code, message):
        super().__init__(message)
        self.code = code


def failure_code(exc):
    """Classify at the source, where concrete exception types are still available."""
    if isinstance(exc, InferenceError):
        return exc.code
    # Loading torch in the HTTP process would duplicate the inference runtime.
    torch = sys.modules.get("torch")
    if isinstance(exc, MemoryError) or isinstance(exc, getattr(torch, "OutOfMemoryError", ())):
        return "out_of_memory"
    if isinstance(exc, getattr(torch, "AcceleratorError", ())) and getattr(exc, "error_code", None) == 2:
        return "out_of_memory"
    if isinstance(exc, ValueError):
        return "invalid_request"
    return "inference_failed"


def _smaller_retry(job, output_dir):
    import engine46

    if job.get("selection") or job.get("expansion") or job.get("variation"):
        return None
    width, height = job.get("width"), job.get("height")
    if not width or not height:
        return None
    root = Path(output_dir)
    base = job.get("init_image")
    if job.get("action") == "upscale" and job.get("factor") == 4:
        import image_actions
        from PIL import Image

        with Image.open(root / base) as image:
            w, h = image_actions.upscale_size(image.size, 2, job.get("upscale_mode", "natural"))
        return dict(width=w, height=h, changes={"factor": 2})
    if job.get("edit_method") == "edit" and job.get("edit_size") != "small":
        w, h = engine46.canvas(root / base, "small")
        changes = {"edit_size": "small"}
    elif job.get("action") == "generate" and "mode" in job:
        # Closest to the small canvas budget at this exact aspect on the 16px grid.
        divisor = math.gcd(width, height)
        dx, dy = 16 * width // divisor, 16 * height // divisor
        steps = round(math.sqrt(engine46.SMALL_AREA / (dx * dy)))
        w, h = dx * steps, dy * steps
        if min(w, h) < 256:
            return None
        changes = {"width": w, "height": h}
    else:
        return None
    if w * h >= width * height:
        return None
    if base:
        grid = engine46.render_grid(w, h)
        refs = engine46.reference_plan(
            root / base, [root / name for name in job.get("reference_images", [])],
            grid, compose=job.get("action") == "generate", style=job.get("meta", {}).get("style_reference"))
        # A smaller canvas can still exceed the limit due to unchanged extra references.
        engine46.check_edit_tokens([size for _, size in refs], engine46.LOW_MEMORY_BUDGET, grid)
    return dict(width=w, height=h, changes=changes)


def describe_failure(job, exc, output_dir):
    code = failure_code(exc)
    result = {"error": str(exc) or type(exc).__name__, "error_code": code}
    if code in ("out_of_memory", "memory_budget", "reference_limit"):
        try:
            retry = _smaller_retry(job, output_dir)
        except (OSError, ValueError, InferenceError):
            # Inputs may have disappeared or the proposed workload still exceeds limits.
            retry = None
        if retry:
            result["retry"] = retry
    return result
