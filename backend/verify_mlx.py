"""Check the Apple Silicon runtime after install: the pinned model files, and that the image model
samples, with and without references and with the fused attention kernel, on a tiny synthetic checkpoint."""

import hashlib
import json
import sys
import tempfile
from pathlib import Path

from mlx_runtime import MANIFEST, MODELS, VERIFIED, fingerprint


def check_models():
    for spec in json.loads(MANIFEST.read_text(encoding="utf-8")).values():
        folder = MODELS / spec["folder"]
        for name, digest in spec["files"].items():
            path = folder / name
            if not path.is_file():
                raise RuntimeError(f"Missing {path}. Run Install again.")
            with path.open("rb") as f:
                if hashlib.file_digest(f, "sha256").hexdigest() != digest:
                    raise RuntimeError(f"{path} does not match its published checksum. "
                                       "Delete it and run Install again.")


def check_sampling():
    import mlx.core as mx
    import numpy as np
    from mlx.utils import tree_flatten
    from mflux.models.ideogram4_6.model.ideogram4_6_transformer import Ideogram46Config, Ideogram46Transformer
    from mlx_image import ImageModel, sigmas
    from pipeline import SCHEDULE

    if not mx.metal.is_available() or mx.default_device() != mx.gpu:
        raise RuntimeError("MLX requires an available Metal GPU.")
    mx.random.seed(42)
    config = Ideogram46Config(emb_dim=256, num_layers=1, num_heads=1, intermediate_size=256, llm_features_dim=128)
    # In BF16, as ComfyUI's checkpoint: the fused attention kernel has no float32 version at this head size.
    weights = {k: v.astype(mx.bfloat16) for k, v in tree_flatten(Ideogram46Transformer(config).parameters())}
    # Reproduce the ComfyUI checkpoint layout, including its implicit frequencies.
    weights.pop("rotary_emb.inv_freq")
    prefix = "layers.0.attention."
    weights[prefix + "qkv.weight"] = mx.concatenate(
        [weights.pop(prefix + "to_" + name + ".weight") for name in "qkv"], axis=0)
    weights[prefix + "o.weight"] = weights.pop(prefix + "to_out.0.weight")
    with tempfile.TemporaryDirectory() as tmp:
        checkpoint = Path(tmp) / "tiny.safetensors"
        mx.save_safetensors(str(checkpoint), {"model.diffusion_model." + k: v for k, v in weights.items()})
        model = ImageModel(checkpoint, config=config)
    canvas = mx.zeros((1, 128, 2, 4))
    text = mx.ones((1, 3, 128))
    schedule = sigmas(2, 64, 32, **SCHEDULE)
    previous = None
    for references in ([], [canvas], [canvas, canvas]):
        result = np.array(model.sample(text, references, canvas, 7, schedule))
        if result.shape != (1, 128, 2, 4) or not np.isfinite(result).all():
            raise RuntimeError("MLX failed the synthetic sampling check.")
        if previous is not None and np.array_equal(previous, result):
            raise RuntimeError("MLX ignored the additional reference.")
        previous = result
    # The fused kernel that large pictures use, at the image model's head size (256). Rounding moves it
    # from the default attention by under 0.01 here.
    fused = np.array(model.sample(text, [canvas], canvas, 7, schedule, fused_attention=True))
    if not np.allclose(fused, np.array(model.sample(text, [canvas], canvas, 7, schedule)), atol=0.05):
        raise RuntimeError("MLX failed the synthetic sampling check with its fused attention kernel.")


def main():
    # A partial install (including a failed re-check) must not enable the runtime.
    if Path(sys.prefix).resolve() != VERIFIED.parent.resolve():
        raise RuntimeError("Run this check with the Python interpreter in edit-runtime/mlx-env.")
    VERIFIED.unlink(missing_ok=True)
    check_models()
    check_sampling()
    VERIFIED.write_bytes(fingerprint())
    print("MLX passed the model file and sampling checks.")


if __name__ == "__main__":
    main()
