"""Validate the managed model files without materializing tensors or loading a GPU."""

import argparse
import hashlib
import json
import stat
from functools import lru_cache
from pathlib import Path
from uuid import uuid4


WEIGHTS = json.loads(Path(__file__).with_name("weights.json").read_text(encoding="utf-8"))


@lru_cache(maxsize=32)
def _valid(path, sha256, fingerprint):
    # The fingerprint invalidates cached results when a file changes between health polls.
    if sha256:
        with path.open("rb") as f:
            return hashlib.file_digest(f, "sha256").hexdigest() == sha256

    from safetensors import SafetensorError, safe_open

    try:
        # Only read the header. A health probe must not map multi-GB tensor
        # payloads while the renderer is using the same files.
        with safe_open(str(path), framework="numpy", backend="pread") as tensors:
            return bool(tensors.keys())
    except SafetensorError:
        return False


def _check(path, sha256):
    info = path.stat()
    if not stat.S_ISREG(info.st_mode):
        raise OSError(f"Expected a model file at {path}")
    return _valid(path, sha256, (info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns))


def weight_ready(path, sha256=None):
    """Health checks never rename or modify files."""
    try:
        return _check(path, sha256)
    except OSError:
        return False


def wanted(key, profile):
    """nvidia and bf16 install their own image model and Qwen. mlx reads the BF16 image model with the
    MLX runtime's 8-bit Qwen (mlx_models.json), so it skips the BF16 Qwen."""
    prefix = key.partition("_")[0]
    if profile == "mlx":
        return prefix != "nvidia" and key != "bf16_encoder"
    return prefix not in ("nvidia", "bf16") or prefix == profile


def verify(models, profile, *, prepare=False):
    """Quarantine only confirmed bad downloads. Leave other profiles and custom files alone."""
    missing = []
    for key, spec in WEIGHTS.items():
        if not wanted(key, profile):
            continue
        path = models / spec["folder"] / spec["name"]
        try:
            if _check(path, spec.get("sha256")):
                continue
        except FileNotFoundError:
            if path.is_symlink():
                raise OSError(f"Broken model link at {path}. Repair the link and run Install again.")
        else:
            backup = path.with_name(f"{path.name}.invalid-{uuid4().hex[:12]}")
            path.rename(backup)
            print(f"Invalid model file preserved at {backup}", flush=True)
        missing.append(path.name)
    if missing and not prepare:
        raise ValueError("Missing or invalid models. Run Install again. " + ", ".join(missing))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("profile", choices=("nvidia", "bf16", "mlx"))
    parser.add_argument("--prepare", action="store_true", help="Allow missing files before downloading.")
    args = parser.parse_args()
    core = Path(__file__).resolve().parent.parent / "edit-runtime" / "ComfyUI"
    if not (core / "comfy_extras/nodes_ideogram4.py").is_file():
        raise SystemExit("Missing Ideogram support. Check the edit-runtime/ComfyUI installation.")
    verify(core / "models", args.profile, prepare=args.prepare)
