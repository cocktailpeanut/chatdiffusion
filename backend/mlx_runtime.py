"""Where the Apple Silicon runtime lives and whether it is installed. Light enough for the web server:
it never imports MLX or starts a Metal context."""
import json
import os
import platform
import sys
from pathlib import Path

from verify_weights import weight_ready

ROOT = Path(__file__).resolve().parents[1] / "edit-runtime"
MLX_PYTHON = ROOT / "mlx-env" / "bin" / "python"
MODELS = ROOT / "mlx-models"
REQUIREMENTS = Path(__file__).with_name("requirements-mlx.txt")
MANIFEST = Path(__file__).with_name("mlx_models.json")
VERIFIED = MLX_PYTHON.parents[1] / ".chatdiffusion-verified"


# macOS 14 runs Darwin 23. The pinned MLX is published for macOS 14 and newer on Apple Silicon.
DARWIN_MIN = 23


def supported():
    """Apple Silicon with macOS 14 or newer runs everything on MLX. Other platforms run ComfyUI."""
    return (sys.platform == "darwin" and platform.machine() == "arm64"
            and int(os.uname().release.split(".")[0]) >= DARWIN_MIN)


def fingerprint():
    """What verify_mlx.py checked: the pinned packages and the pinned model files."""
    return REQUIREMENTS.read_bytes() + MANIFEST.read_bytes()


def models_ready():
    for spec in json.loads(MANIFEST.read_text(encoding="utf-8")).values():
        folder = MODELS / spec["folder"]
        if not (folder / "config.json").is_file():
            return False
        if not all(weight_ready(folder / name) for name in spec["files"] if name.endswith(".safetensors")):
            return False
    return True


def verified():
    if not MLX_PYTHON.is_file():
        return False
    try:
        if VERIFIED.read_bytes() != fingerprint():
            return False
    except OSError:
        return False
    packages = MLX_PYTHON.parents[1] / "lib/python3.12/site-packages"
    return ((packages / "mflux/models/ideogram4_6/model/ideogram4_6_transformer/transformer.py").is_file()
            and (packages / "mlx_vlm/models/qwen3_vl").is_dir()
            and any((packages / "mlx").glob("core.*.so")) and models_ready())
