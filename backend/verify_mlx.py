"""Exercise the sampler on a tiny synthetic checkpoint during optional setup."""

import sys
import tempfile
from pathlib import Path

from mlx_sampler import REQUIREMENTS, VERIFIED, pack_inputs, run


def verify():
    import mlx.core as mx
    import numpy as np
    from mlx.utils import tree_flatten
    from mflux.models.ideogram4_6.transformer import Ideogram46Config, Ideogram46Transformer

    if not mx.metal.is_available() or mx.default_device() != mx.gpu:
        raise RuntimeError("MLX requires an available Metal GPU.")
    mx.random.seed(42)
    config = Ideogram46Config(emb_dim=256, num_layers=1, num_heads=1, intermediate_size=256,
                              llm_features_dim=128)
    weights = dict(tree_flatten(Ideogram46Transformer(config).parameters()))
    # Reproduce the Comfy checkpoint layout, including its implicit frequencies.
    weights.pop("rotary_emb.inv_freq")
    prefix = "layers.0.attention."
    weights[prefix + "qkv.weight"] = mx.concatenate(
        [weights.pop(prefix + "to_" + name + ".weight") for name in "qkv"], axis=0)
    weights[prefix + "o.weight"] = weights.pop(prefix + "to_out.0.weight")
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        checkpoint = folder / "tiny.safetensors"
        mx.save_safetensors(str(checkpoint), weights)
        noise = np.ones((1, 128, 2, 4), dtype=np.float32)
        text = np.ones((1, 3, 128), dtype=np.float32)
        previous = None
        for references in ([], [noise], [noise, noise]):
            inputs = pack_inputs(text, references, noise, 65536)
            np.savez(folder / "inputs.npz", **inputs, sigmas=np.array([1., .5, 0.]))
            run(checkpoint, folder, config=config)
            result = np.load(folder / "output.npy", allow_pickle=False)
            if result.shape != (1, 8, 128) or not np.isfinite(result).all() or np.array_equal(result, inputs["noise"]):
                raise RuntimeError("MLX failed the synthetic sampling check.")
            if previous is not None and np.array_equal(previous, result):
                raise RuntimeError("MLX ignored the additional reference.")
            previous = result
    print("MLX passed text and reference sampling checks.")


def main():
    # A partial install (including a failed re-check) must not enable the UI.
    if Path(sys.prefix).resolve() != VERIFIED.parent.resolve():
        raise RuntimeError("Run this check with the Python interpreter in edit-runtime/mlx-env.")
    VERIFIED.unlink(missing_ok=True)
    verify()
    VERIFIED.write_bytes(REQUIREMENTS.read_bytes())


if __name__ == "__main__":
    main()
