"""Optional Apple Silicon sampler. Comfy owns encoding, VAE and compositing.

Only tensors cross the process boundary. The optional environment contains
mflux and its own dependencies. It never opens the app library or downloads
model weights.
"""
from contextlib import nullcontext
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np


MLX_PYTHON = Path(__file__).resolve().parents[1] / "edit-runtime/mlx-env/bin/python"
REQUIREMENTS = Path(__file__).with_name("requirements-mlx.txt")
VERIFIED = MLX_PYTHON.parents[1] / ".chatdiffusion-verified"


def verified():
    """The health endpoint must not import MLX or start a Metal context."""
    if not MLX_PYTHON.is_file():
        return False
    try:
        if VERIFIED.read_bytes() != REQUIREMENTS.read_bytes():
            return False
    except OSError:
        return False
    packages = MLX_PYTHON.parents[1] / "lib/python3.12/site-packages"
    return ((packages / "mflux/models/ideogram4_6/transformer.py").is_file()
            and any((packages / "mlx").glob("core.*.so")))


def pack_inputs(text, references, noise, offset):
    """Ideogram 4.6 packs reference patches as 4×4 cells and output patches as 2×2."""
    def grid(height, width, start):
        rows, cols = np.indices((height, width)).reshape(2, -1)
        return np.stack([np.zeros_like(rows), rows, cols], axis=1) + start

    positions = [np.repeat(np.arange(text.shape[1])[:, None], 3, axis=1)]
    ref_tokens = []
    start = text.shape[1]
    for ref in references:
        _, channels, h, w = ref.shape
        if channels != 128 or h % 2 or w % 2:
            raise ValueError("MLX requires reference sides divisible by 32 pixels.")
        rh, rw = h // 2, w // 2
        cells = ref.reshape(1, 32, 2, 2, rh, 2, rw, 2)
        ref_tokens.append(cells.transpose(0, 4, 6, 5, 2, 7, 3, 1).reshape(1, rh * rw, 512))
        positions.append(grid(rh, rw, start))
        start += max(rh, rw) + 1
    refs = np.concatenate(ref_tokens, axis=1) if ref_tokens else np.empty((1, 0, 512), np.float32)
    _, _, h, w = noise.shape
    positions.append(grid(h, w, offset))
    tokens = noise.reshape(1, 32, 2, 2, h, w).transpose(0, 4, 5, 2, 3, 1).reshape(1, h*w, 128)
    return dict(text=text, refs=refs, noise=tokens, positions=np.concatenate(positions)[None].astype(np.int32))


def unpack_output(tokens, h, w):
    return tokens.reshape(1, h, w, 2, 2, 32).transpose(0, 5, 3, 4, 1, 2).reshape(1, 128, h, w)


def sample(weights, cond, latent, seed, sigmas, phase, progress, *, scratch=None):
    import torch
    import comfy.sample
    from comfy.latent_formats import Ideogram46
    from comfy.ldm.ideogram4.model import ASSISTANT_PROMPT_TOKENS, IMAGE_POSITION_OFFSET

    (text, meta), = cond
    if meta.get("attention_mask") is not None:
        text = text[:, meta["attention_mask"][0].bool().to(text.device)]
    fmt = Ideogram46()
    refs = [fmt.process_in(ref.float().cpu()).numpy() for ref in meta.get("reference_latents", ())]
    if refs:
        text = text[:, :-ASSISTANT_PROMPT_TOKENS]
    noise = comfy.sample.prepare_noise(latent["samples"], seed).cpu().float().numpy()
    arrays = pack_inputs(text.cpu().float().numpy(), refs, noise, IMAGE_POSITION_OFFSET)
    with (nullcontext(scratch) if scratch else tempfile.TemporaryDirectory(prefix="chatdiffusion-mlx-")) as tmp:
        folder = Path(tmp)
        np.savez(folder / "inputs.npz", **arrays, sigmas=sigmas.cpu().numpy())
        command = [str(MLX_PYTHON), "-u", str(Path(__file__).resolve()), str(weights), tmp]
        with subprocess.Popen(command, stdout=subprocess.PIPE, text=True) as child:
            for line in child.stdout:
                if line.startswith("step="):
                    step = int(line.split("=")[1])
                    if step == 0:
                        phase("sampling")
                    progress(step, len(sigmas) - 1)
                else:
                    print(line, file=sys.stderr, end="")
            if child.wait():
                raise RuntimeError("MLX sampling failed. See the start log or choose Standard in Settings.")
        tokens = np.load(folder / "output.npy", allow_pickle=False)
    return {"samples": fmt.process_out(torch.from_numpy(unpack_output(tokens, *noise.shape[-2:])))}


def transformer_weights(source):
    """Adapt Comfy fused attention to mflux's three linear projections."""
    for key, value in source.items():
        key = key.removeprefix("model.diffusion_model.")
        if key.endswith(".attention.qkv.weight"):
            if value.shape[0] % 3:
                raise ValueError("Invalid fused attention weight.")
            size = value.shape[0] // 3
            for i, letter in enumerate("qkv"):
                yield key.replace(".qkv.", f".to_{letter}."), value[i*size:(i+1)*size]
        else:
            yield key.replace(".attention.o.", ".attention.to_out.0."), value


def run(weights, folder, *, config=None):
    import mlx.core as mx
    import mlx.nn as nn
    from mlx.utils import tree_flatten
    from mflux.models.ideogram4_6.transformer import (
        Ideogram46Transformer, LLM_TOKEN, OUTPUT_IMAGE, REFERENCE_LATENT,
    )

    # Comfy and the MLX subprocess share unified memory. Release BF16 sources
    # as each group of projections is quantized instead of staging every layer.
    mx.set_cache_limit(1024**3)
    model = Ideogram46Transformer(config)
    tensors = dict(transformer_weights(mx.load(str(weights))))
    # Comfy computes rotary frequencies from the model configuration. mflux
    # includes that deterministic buffer in its strict parameter inventory.
    tensors.setdefault("rotary_emb.inv_freq", model.rotary_emb.inv_freq)
    model.load_weights(list(tensors.items()), strict=True)
    del tensors
    nn.quantize(model, bits=4, group_size=64, mode="affine",
                class_predicate=lambda _, layer: isinstance(layer, nn.Linear) and layer.weight.shape[1] % 64 == 0)
    params = tree_flatten(model.parameters())
    for start in range(0, len(params), 12):
        mx.eval([value for _, value in params[start:start + 12]])
    del params
    mx.clear_cache()
    with np.load(folder / "inputs.npz", allow_pickle=False) as data:
        text, refs, z, positions = (mx.array(data[key]) for key in ("text", "refs", "noise", "positions"))
        sigmas = data["sigmas"].tolist()
    # Comfy FLOW starts from sigma * noise on the empty output canvas.
    # The Ideogram scheduler clamps the first sigma just below one.
    z = z * sigmas[0]
    n, r, output = text.shape[1], refs.shape[1], z.shape[1]
    indicator = mx.array([[LLM_TOKEN] * n + [REFERENCE_LATENT] * r + [OUTPUT_IMAGE] * output], dtype=mx.int32)
    segments = mx.ones_like(indicator)
    print("step=0", flush=True)
    embedded = model.embed_llm(text, indicator[:, :n])
    embedding = mx.pad(embedded, [(0, 0), (0, r + output), (0, 0)])
    references = mx.pad(refs, [(0, 0), (n, output), (0, 0)])
    padding = mx.zeros((1, n + r, z.shape[-1]), dtype=z.dtype)
    mx.eval(embedding, references)
    # Comfy uses descending noise sigmas. The native transformer predicts
    # velocity in the opposite direction, from noise (time 0) to clean (1).
    for i, (sigma, following) in enumerate(zip(sigmas, sigmas[1:]), 1):
        velocity = model(x=mx.concatenate([padding, z], axis=1), t=mx.array([1.0 - sigma]),
                         ref_latents=references, position_ids=positions, segment_ids=segments,
                         indicator=indicator, llm_embedding=embedding)
        z = z + velocity[:, n + r:] * (sigma - following)
        mx.eval(z)
        print(f"step={i}", flush=True)
    result = np.asarray(z)
    if not np.isfinite(result).all():
        raise RuntimeError("MLX produced non-finite image latents.")
    np.save(folder / "output.npy", result, allow_pickle=False)


if __name__ == "__main__":
    run(Path(sys.argv[1]), Path(sys.argv[2]))
