"""Ideogram 4.6 on MLX for the Apple Silicon worker.

mflux supplies the image model, the autoencoder and the prompt encoder. Everything around them follows
the ComfyUI nodes the Windows and Linux renderer runs: the scheduler, the noise for a seed, Euler
sampling with an optional noise mask, the packing of reference pictures, and Snapback, which is
ComfyUI's own code. Latents keep
ComfyUI's layout, [1, 128, H/16, W/16] with 128 = 32 channels × 2 × 2, normalized for Ideogram 4.6.
"""
import json
import math
from pathlib import Path

import numpy as np

LOGSNR_MIN, LOGSNR_MAX = -15.0, 18.0
IMAGE_POSITION_OFFSET = 65536


def sigmas(steps, width, height, mu, std, alpha):
    """Ideogram4Scheduler (ComfyUI's ideogram4_sigmas): descending float32 sigmas, steps + 1 of them, ending at 0."""
    import torch

    mean = mu + alpha * math.log(width * height / (512 * 512))
    u = torch.linspace(0.0, 1.0, steps + 1, dtype=torch.float64)
    t = 1.0 - torch.special.expit(mean + std * torch.special.ndtri(u))
    t = t.clamp(1.0 / (1.0 + math.exp(0.5 * LOGSNR_MAX)), 1.0 / (1.0 + math.exp(0.5 * LOGSNR_MIN)))
    result = (1.0 - t).flip(0)
    result[-1] = 0.0
    return result.to(torch.float32).numpy()


def noise(shape, seed):
    """ComfyUI's RandomNoise: the same pictures for the same seed on every platform."""
    import torch

    return torch.randn(shape, dtype=torch.float32, generator=torch.manual_seed(seed), device="cpu").numpy()


def to_tokens(latent):
    """[1, 128, h, w] to the transformer's [1, h·w, 128], each token ordered (row, column, channel)."""
    _, _, h, w = latent.shape
    return latent.reshape(1, 32, 2, 2, h, w).transpose(0, 4, 5, 2, 3, 1).reshape(1, h * w, 128)


def from_tokens(tokens, h, w):
    return tokens.reshape(1, h, w, 2, 2, 32).transpose(0, 5, 3, 4, 1, 2).reshape(1, 128, h, w)


def grid_positions(h, w, start):
    rows, cols = np.indices((h, w)).reshape(2, -1)
    return np.stack([np.zeros_like(rows), rows, cols], axis=1) + start


def reference_tokens(references, start):
    """Reference pictures enter as 4×4 cells (512 values) with their own position blocks, as in ComfyUI."""
    tokens, positions = [], []
    for ref in references:
        _, channels, h, w = ref.shape
        if channels != 128 or h % 2 or w % 2:
            raise ValueError("Reference sides must be multiples of 32 pixels.")
        rh, rw = h // 2, w // 2
        cells = ref.reshape(1, 32, 2, 2, rh, 2, rw, 2)
        tokens.append(cells.transpose(0, 4, 6, 5, 2, 7, 3, 1).reshape(1, rh * rw, 512))
        positions.append(grid_positions(rh, rw, start))
        start += max(rh, rw) + 1
    if not tokens:
        return np.empty((1, 0, 512), np.float32), np.empty((0, 3), np.int64)
    return np.concatenate(tokens, axis=1), np.concatenate(positions)


def euler(predict, start, source, schedule, keep=None, progress=None):
    """ComfyUI's KSAMPLER with sample_euler, through KSamplerX0Inpaint when there is a noise mask.

    predict(x, sigma) returns the model's denoised tokens. keep is 1 - the noise mask: where it is 1, the
    sampler is held on the noised source at every step and the prediction is replaced by the source."""
    import mlx.core as mx

    # Python floats: a NumPy scalar on the left of an MLX array would turn the product into NumPy.
    schedule = [float(sigma) for sigma in schedule]
    x = schedule[0] * start + (1.0 - schedule[0]) * source
    for i, (sigma, following) in enumerate(zip(schedule, schedule[1:]), 1):
        current = x if keep is None else x * (1 - keep) + (sigma * start + (1 - sigma) * source) * keep
        denoised = predict(current, sigma)
        if keep is not None:
            denoised = denoised * (1 - keep) + source * keep
        x = x + (x - denoised) / sigma * (following - sigma)
        mx.eval(x)
        if progress:
            progress(i, len(schedule) - 1)
    return x


def mask_to_grid(mask, h, w):
    """ComfyUI's reshape_mask: a [1, H, W] noise mask resized bilinearly to the latent grid."""
    import torch

    mask = torch.as_tensor(mask, dtype=torch.float32)
    mask = mask.reshape(-1, 1, mask.shape[-2], mask.shape[-1])
    return torch.nn.functional.interpolate(mask, size=(h, w), mode="bilinear")[0, 0].numpy()


class Autoencoder:
    """The Flux.2 autoencoder from ComfyUI's model file, with Ideogram 4.6's latent normalization."""

    def __init__(self, path):
        import mlx.core as mx
        from mflux.models.common.vae.block_decoder import VAEBlockDecoder
        from mflux.models.common.weights.loading.weight_applier import WeightApplier
        from mflux.models.common.weights.loading.weight_definition import ComponentDefinition
        from mflux.models.common.weights.loading.weight_loader import WeightLoader
        from mflux.models.flux2.model.flux2_vae.vae import Flux2VAE
        from mflux.models.flux2.weights.flux2_weight_mapping import Flux2WeightMapping
        from mflux.models.ideogram4.latent_creator.ideogram4_latent_creator import Ideogram4LatentCreator

        path = Path(path)
        # Ideogram's MLX port measured bfloat16 decoding at 4.5 times torch's error. float32 matches it.
        component = ComponentDefinition(name="vae", hf_subdir=path.parent.name, num_blocks=4, precision=mx.float32,
                                        skip_quantization=True, mapping_getter=Flux2WeightMapping.get_vae_mapping,
                                        weight_files=[path.name])
        self.vae = Flux2VAE()
        # mflux's low-memory decoder runs each layer in strips of rows, with the GroupNorm statistics of the
        # whole picture, so the colours do not shift between strips. Its working memory is about 2.5 GiB per
        # megapixel; the full-picture decoder's was about 9. The pictures differ by less than their 8-bit
        # rounding (62 dB PSNR), because it also starts from a bfloat16 latent.
        self.vae.decode_mode = VAEBlockDecoder.LOW_MEMORY
        WeightApplier.apply_and_quantize_single(WeightLoader.load_single_local(component, path.parent.parent),
                                                self.vae, component, None)
        mx.eval(self.vae.parameters())
        # mflux stores the statistics per (row, column, channel). ComfyUI's channels are (channel, row, column).
        shift, scale = Ideogram4LatentCreator.get_latent_norm()
        self.shift = shift.reshape(2, 2, 32).transpose(2, 0, 1).reshape(1, 128, 1, 1)
        self.scale = scale.reshape(2, 2, 32).transpose(2, 0, 1).reshape(1, 128, 1, 1)

    def encode(self, image):
        import mlx.core as mx

        # ComfyUI's order: 8-bit pixels / 255 (load_reference), then * 2 - 1 (the autoencoder's process_input).
        x = mx.array(pixels(image) * 2.0 - 1.0)[None]
        z = encode_in_strips(self.vae, x)
        _, c, lh, lw = z.shape
        z = z.reshape(1, c, lh // 2, 2, lw // 2, 2).transpose(0, 1, 3, 5, 2, 4).reshape(1, 4 * c, lh // 2, lw // 2)
        latent = (z - self.shift) / self.scale
        mx.eval(latent)
        return latent

    def empty(self, width, height):
        """EmptyFlux2LatentImage, and ReferenceMultiLatent's first reference × 0: zeros. ComfyUI's sampler
        does not map an all-zero latent into Ideogram's normalization (samplers.py, "Don't shift the empty
        latent image"), so the model starts from zeros here too."""
        import mlx.core as mx

        return mx.zeros((1, 128, height // 16, width // 16), dtype=mx.float32)

    def decode(self, latent):
        """[H, W, 3] floats in 0..1, as ComfyUI's VAEDecode returns them. to_image makes the 8-bit picture."""
        import mlx.core as mx

        z = latent * self.scale + self.shift
        _, _, h, w = z.shape
        z = z.reshape(1, 32, 2, 2, h, w).transpose(0, 1, 4, 2, 5, 3).reshape(1, 32, 2 * h, 2 * w)
        x = np.array(self.vae.decode(z)[0].transpose(1, 2, 0).astype(mx.float32))
        # The autoencoder's process_output.
        return np.clip((x + 1.0) / 2.0, 0.0, 1.0)


# ---- The autoencoder's encoder in strips of rows ------------------------------------------------------------
# Flux2VAE.encode runs each layer on the whole picture at once, and a 3x3 convolution expands its input
# ninefold: about 8 GiB per megapixel. These functions do the same arithmetic with the same layers, in the
# same order and dtypes, a strip of rows at a time, the way mflux's VAEBlockDecoder decodes. Each GroupNorm
# still uses the statistics of the whole picture, each strip carries the rows its convolutions read across
# its edges, and the mid-block attention runs in chunks of queries. Tensors are [batch, rows, columns, channels].

STRIP_ELEMENTS = 1 << 24  # the input of one strip's convolution: 64 MB in float32
ATTENTION_ELEMENTS = 1 << 27  # the scores of one chunk of attention queries


def encode_in_strips(vae, x):
    """Flux2VAE.encode for x in [1, H, W, 3]: the latent in [1, 32, H/8, W/8]."""
    import mlx.core as mx

    encoder = vae.encoder
    x = conv3x3_strips(encoder.conv_in, lambda a, b: x[:, a:b], *x.shape[1:3])
    for block in encoder.down_blocks:
        for resnet in block.resnets:
            x = resnet_strips(resnet, x)
        for downsampler in block.downsamplers:
            x = downsample_strips(downsampler.conv, x)
    x = resnet_strips(encoder.mid_block.resnets[0], x)
    for attention in encoder.mid_block.attentions:
        x = attention_chunks(attention, x)
    x = resnet_strips(encoder.mid_block.resnets[1], x)
    # Flux2Encoder's conv_norm_out, SiLU and conv_out, then Flux2VAE.encode's quant_conv and mean.
    statistics = group_statistics(x, encoder.conv_norm_out)
    x = conv3x3_strips(encoder.conv_out, lambda a, b: norm_silu(x[:, a:b], encoder.conv_norm_out, *statistics),
                       *x.shape[1:3])
    moments = vae.quant_conv(x)
    mean = moments[..., :moments.shape[-1] // 2]
    latent = ((mean - vae.shift_factor) * vae.scaling_factor).transpose(0, 3, 1, 2)
    mx.eval(latent)
    return latent


def strip_rows(width, channels):
    return max(8, STRIP_ELEMENTS // (width * channels))


def evaluated(parts):
    """One array from the strips, evaluated so the strips can be freed."""
    import mlx.core as mx

    joined = parts[0] if len(parts) == 1 else mx.concatenate(parts, axis=1)
    mx.eval(joined)
    return joined


def group_statistics(x, norm):
    """The mean and 1/std of each of norm's groups over the whole picture, in float32, as a PyTorch-style
    GroupNorm computes them."""
    import mlx.core as mx

    batch, height, width, channels = x.shape
    groups, step = norm.num_groups, strip_rows(width, channels)
    count = height * width * (channels // groups)

    def strips():
        for r0 in range(0, height, step):
            yield x[:, r0:r0 + step].astype(mx.float32).reshape(batch, -1, groups, channels // groups)

    total = mx.zeros((batch, groups), dtype=mx.float32)
    for rows in strips():
        total = total + rows.sum(axis=(1, 3))
        mx.eval(total)
    mean = total / count
    squares = mx.zeros((batch, groups), dtype=mx.float32)
    for rows in strips():
        squares = squares + ((rows - mean[:, None, :, None]) ** 2).sum(axis=(1, 3))
        mx.eval(squares)
    return mean, mx.rsqrt(squares / count + norm.eps)


def norm_silu(rows, norm, mean, inv_std):
    """The encoder's norm(x.astype(float32)).astype(precision) and SiLU, for some rows of x."""
    import mlx.core as mx
    import mlx.nn as nn
    from mflux.models.common.config.model_config import ModelConfig

    batch, height, width, channels = rows.shape
    groups = norm.num_groups
    x = rows.astype(mx.float32).reshape(batch, height, width, groups, channels // groups)
    x = ((x - mean[:, None, None, :, None]) * inv_std[:, None, None, :, None]).reshape(batch, height, width, channels)
    return nn.silu((norm.weight * x + norm.bias).astype(ModelConfig.precision))


def conv3x3_strips(conv, source, height, width, residual=None):
    """conv (3x3, stride 1, padding 1) on the rows source(a, b) returns, a strip at a time, plus
    residual(r0, r1) for each strip of output rows when given."""
    import mlx.core as mx

    step = strip_rows(width, conv.weight.shape[-1])
    parts = []
    for r0 in range(0, height, step):
        r1 = min(r0 + step, height)
        # One row above and below the strip; zero padding only at the picture's edges.
        rows = mx.pad(source(max(r0 - 1, 0), min(r1 + 1, height)),
                      ((0, 0), (int(r0 == 0), int(r1 == height)), (1, 1), (0, 0)))
        part = mx.conv2d(rows, conv.weight) + conv.bias
        if residual is not None:
            part = part + residual(r0, r1)
        mx.eval(part)
        parts.append(part)
    return evaluated(parts)


def resnet_strips(block, x):
    """Flux2ResnetBlock2D: norm1, SiLU, conv1, norm2, SiLU, conv2, plus the input or its 1x1 shortcut."""
    height, width = x.shape[1:3]
    statistics = group_statistics(x, block.norm1)
    h = conv3x3_strips(block.conv1, lambda a, b: norm_silu(x[:, a:b], block.norm1, *statistics), height, width)
    statistics = group_statistics(h, block.norm2)

    def residual(r0, r1):
        return x[:, r0:r1] if block.conv_shortcut is None else block.conv_shortcut(x[:, r0:r1])

    return conv3x3_strips(block.conv2, lambda a, b: norm_silu(h[:, a:b], block.norm2, *statistics),
                          height, width, residual)


def downsample_strips(conv, x):
    """Flux2Downsample2D: one zero row and column after the picture, then conv (3x3, stride 2, no padding)."""
    import mlx.core as mx

    height, width = x.shape[1:3]
    out = (height + 1 - 3) // 2 + 1
    step = strip_rows(width, x.shape[-1]) // 2 or 1
    parts = []
    for r0 in range(0, out, step):
        r1 = min(r0 + step, out)
        # Output row i reads input rows 2i to 2i + 2; the row after the last is the zero padding.
        a, b = 2 * r0, 2 * r1 + 1
        rows = mx.pad(x[:, a:min(b, height)], ((0, 0), (0, max(b - height, 0)), (0, 1), (0, 0)))
        part = mx.conv2d(rows, conv.weight, stride=2) + conv.bias
        mx.eval(part)
        parts.append(part)
    return evaluated(parts)


def attention_chunks(block, x):
    """Flux2AttentionBlock, with the queries in chunks so the scores never cover the whole picture at once."""
    import mlx.core as mx
    from mflux.models.common.config.model_config import ModelConfig

    batch, height, width, channels = x.shape
    tokens = height * width
    normed = block.group_norm(x.astype(mx.float32)).astype(ModelConfig.precision)
    q, k, v = (projection(normed).reshape(batch, tokens, 1, channels).transpose(0, 2, 1, 3)
               for projection in (block.to_q, block.to_k, block.to_v))
    mx.eval(q, k, v)
    scale = 1 / mx.sqrt(q.shape[-1])
    step = max(256, ATTENTION_ELEMENTS // tokens)
    parts = []
    for i in range(0, tokens, step):
        part = mx.fast.scaled_dot_product_attention(q[:, :, i:i + step], k, v, scale=scale)
        mx.eval(part)
        parts.append(part)
    attended = (parts[0] if len(parts) == 1 else mx.concatenate(parts, axis=2))
    attended = attended.transpose(0, 2, 1, 3).reshape(batch, height, width, channels)
    out = x + block.to_out(attended)
    mx.eval(out)
    return out


def pixels(image):
    """A picture as engine46's load_reference passes it: 8-bit RGB / 255, as [H, W, 3] floats."""
    return np.asarray(image.convert("RGB"), dtype=np.float32) / np.float32(255.0)


def to_image(decoded):
    """ComfySteps.to_image's conversion of the decoded floats to the saved 8-bit picture."""
    from PIL import Image

    return Image.fromarray((np.clip(decoded, 0, 1) * 255).round().astype(np.uint8))


class PromptEncoder:
    """The image model's prompt encoder: Qwen3-VL's text layers, sharing the chat model's weights.

    ComfyUI encodes in float32. Running these layers in float32 matches it, where bfloat16
    activations moved some tokens' features far from ComfyUI's.
    """

    def __init__(self, qwen):
        import mlx.nn as nn
        from mlx.utils import tree_flatten
        from mflux.models.ideogram4_6.model.ideogram4_6_text_encoder import Ideogram46TextEncoder

        config = json.loads((qwen.path / "config.json").read_text(encoding="utf-8"))
        text = config["text_config"]
        self.encoder = Ideogram46TextEncoder(
            vocab_size=text["vocab_size"], hidden_size=text["hidden_size"],
            num_hidden_layers=text["num_hidden_layers"], num_attention_heads=text["num_attention_heads"],
            num_key_value_heads=text["num_key_value_heads"], intermediate_size=text["intermediate_size"],
            max_position_embeddings=text["max_position_embeddings"], rope_theta=float(text["rope_theta"]),
            rms_norm_eps=text["rms_norm_eps"], head_dim=text["head_dim"])
        weights = tree_flatten(qwen.model.language_model.model.parameters())
        quantized = {key.removesuffix(".scales") for key, _ in weights if key.endswith(".scales")}
        if quantized:
            q = config["quantization"]
            nn.quantize(self.encoder, group_size=q["group_size"], bits=q["bits"], mode=q.get("mode", "affine"),
                        class_predicate=lambda path, _: path in quantized)
        expected = {key for key, _ in tree_flatten(self.encoder.parameters())} - {"rotary_emb.inv_freq"}
        if {key for key, _ in weights} != expected:
            raise ValueError("The chat model's text layers do not match Ideogram's prompt encoder.")
        # The same arrays: one copy of Qwen in memory. The rotary frequencies are computed, not stored.
        self.encoder.load_weights(weights, strict=False)
        self.tokenizer = qwen.processor.tokenizer
        self.layers = Ideogram46TextEncoder.HIDDEN_STATE_LAYERS

    def __call__(self, prompt, references=False):
        """ComfyUI's CLIPTextEncode. With references the model reads the text without the assistant turn."""
        import mlx.core as mx

        text = f"<|im_start|>user\n{prompt}<|im_end|>\n" + ("" if references else "<|im_start|>assistant\n")
        ids = mx.array(self.tokenizer(text, add_special_tokens=False)["input_ids"], dtype=mx.int32)[None]
        length = ids.shape[1]
        _, hidden = self.encoder(input_ids=ids, attention_mask=mx.ones((1, length), dtype=mx.int32),
                                 output_hidden_states=True, position_ids=mx.arange(length)[None], dtype=mx.float32)
        stacked = mx.stack([hidden[i] for i in self.layers], axis=1)
        # Ideogram's layout: the layers are the innermost axis, feature index = h * layers + layer.
        cond = mx.transpose(stacked, (0, 2, 3, 1)).reshape(1, length, -1)
        mx.eval(cond)
        return cond


def transformer_weights(source):
    """Adapt ComfyUI's fused attention to mflux's three linear projections."""
    for key, value in source.items():
        key = key.removeprefix("model.diffusion_model.")
        if key.endswith(".attention.qkv.weight"):
            if value.shape[0] % 3:
                raise ValueError("Invalid fused attention weight.")
            size = value.shape[0] // 3
            for i, letter in enumerate("qkv"):
                yield key.replace(".qkv.", f".to_{letter}."), value[i * size:(i + 1) * size]
        else:
            yield key.replace(".attention.o.", ".attention.to_out.0."), value


def comfy_names(keys):
    """ComfyUI's name for each checkpoint key: its loader strips any prefix and mounts the transformer
    at diffusion_model."""
    names = {}
    for key in keys:
        stem = key
        for prefix in ("model.diffusion_model.", "diffusion_model."):
            if key.startswith(prefix):
                stem = key[len(prefix):]
                break
        names["diffusion_model." + stem] = key
    return names


def adapter_layers(adapter, names):
    """A diffusion LoRA as (mflux layer, down, up), read with ComfyUI's names and rules. ComfyUI's fused
    Q/K/V patch splits by output rows into mflux's three projections."""
    from diffusion_lora import adapter_patches, unet_aliases

    for name, (down, up) in adapter_patches(adapter, unet_aliases(names)).items():
        if name + ".weight" not in names:
            raise ValueError(f"LoRA target does not exist in Ideogram 4.6: {name}")
        down, up = down.float().numpy(), up.float().numpy()
        stem = name.removeprefix("diffusion_model.")
        if stem.endswith(".attention.qkv"):
            rows = up.shape[0] // 3
            for i, letter in enumerate("qkv"):
                yield stem[:-len("qkv")] + "to_" + letter, down, up[i * rows:(i + 1) * rows]
        elif stem.endswith(".attention.o"):
            yield stem[:-len("o")] + "to_out.0", down, up
        else:
            yield stem, down, up


def low_rank(base, down, up):
    """ComfyUI's bypass LoRA: the layer keeps its weights, BF16 or 8-bit, and adds up(down(x))."""
    import mlx.core as mx
    import mlx.nn as nn

    class LowRank(nn.Module):
        def __init__(self):
            super().__init__()
            self.base = base
            self.down = down.astype(mx.bfloat16) if isinstance(down, mx.array) else mx.array(down, dtype=mx.bfloat16)
            self.up = up.astype(mx.bfloat16) if isinstance(up, mx.array) else mx.array(up, dtype=mx.bfloat16)

        def __call__(self, x):
            return self.base(x) + (x @ self.down.T.astype(x.dtype)) @ self.up.T.astype(x.dtype)

    return LowRank()


class ImageModel:
    """Ideogram 4.6's transformer from ComfyUI's BF16 file, optionally with a LoRA and 8-bit weights."""

    def __init__(self, path, *, bits=None, adapter=None, config=None):
        import mlx.core as mx
        import mlx.nn as nn
        from mlx.utils import tree_flatten, tree_unflatten
        from mflux.models.ideogram4_6.model.ideogram4_6_transformer import Ideogram46Transformer

        self.bits, self.adapter, self.patched = bits, None, []
        self.model = Ideogram46Transformer(config)
        tensors = mx.load(str(path))
        self.names = comfy_names(tensors)
        tensors = dict(transformer_weights(tensors))
        # ComfyUI computes the rotary frequencies from the configuration. mflux lists that buffer.
        tensors.setdefault("rotary_emb.inv_freq", self.model.rotary_emb.inv_freq)
        self.model.load_weights(list(tensors.items()), strict=True)
        del tensors
        if bits:
            nn.quantize(self.model, bits=bits, group_size=64, mode="affine",
                        class_predicate=lambda _, layer: isinstance(layer, nn.Linear) and layer.weight.shape[1] % 64 == 0)
        params = tree_flatten(self.model.parameters())
        for start in range(0, len(params), 12):
            mx.eval([value for _, value in params[start:start + 12]])
        mx.clear_cache()
        self.use_adapter(adapter)

    def use_adapter(self, adapter):
        """Attach a diffusion LoRA, or remove the current one. The image model's own weights never change,
        so switching costs only the LoRA's small matrices."""
        import mlx.core as mx
        from mlx.utils import tree_unflatten

        if adapter == self.adapter:
            return
        layers = dict(self.model.named_modules())
        if self.patched:
            self.model.update_modules(tree_unflatten([(target, layers[target].base) for target in self.patched]))
            self.patched, self.adapter = [], None
            layers = dict(self.model.named_modules())
        if adapter:
            patched = []
            for target, down, up in adapter_layers(adapter, self.names):
                layer = layers[target]
                # A quantized layer packs its inputs; its scales give the true width.
                width = layer.scales.shape[1] * layer.group_size if hasattr(layer, "scales") else layer.weight.shape[1]
                if (width, layer.weight.shape[0]) != (down.shape[1], up.shape[0]):
                    raise ValueError(f"LoRA dimensions do not match {target}")
                patched.append((target, low_rank(layer, down, up)))
            self.model.update_modules(tree_unflatten(patched))
            mx.eval(self.model.parameters())
            self.patched, self.adapter = [target for target, _ in patched], adapter

    def sample(self, cond, references, canvas, seed, schedule, *, mask=None, progress=None, fused_attention=False):
        """ComfyUI's SamplerCustomAdvanced with RandomNoise, BasicGuider and the Euler sampler.

        With a noise mask this is KSamplerX0Inpaint: masked-out tokens are held on the noised source at
        every step and replaced by the source in the model's prediction. fused_attention runs MLX's fused
        attention kernel: slower, but its memory grows with the tokens, not with their square.
        """
        import mlx.core as mx
        from mflux.models.ideogram4_6.model.ideogram4_6_transformer import Ideogram46TokenType as Token

        _, _, h, w = canvas.shape
        n = cond.shape[1]
        refs, ref_positions = reference_tokens([np.array(ref) for ref in references], n)
        r, size = refs.shape[1], h * w
        positions = np.concatenate([np.repeat(np.arange(n)[:, None], 3, axis=1), ref_positions,
                                    grid_positions(h, w, IMAGE_POSITION_OFFSET)])[None]
        positions = mx.array(positions, dtype=mx.int32)
        indicator = mx.array([[Token.LLM_TOKEN] * n + [Token.REFERENCE_LATENT] * r + [Token.OUTPUT_IMAGE] * size],
                             dtype=mx.int32)
        embedding = mx.pad(self.model.embed_llm(cond, indicator[:, :n]), [(0, 0), (0, r + size), (0, 0)])
        references = mx.pad(mx.array(refs), [(0, 0), (n, size), (0, 0)])
        padding = mx.zeros((1, n + r, 128), dtype=mx.float32)
        mx.eval(embedding, references)

        def velocity(x, t):
            out = self.model(x=mx.concatenate([padding, x], axis=1), t=t, ref_latents=references,
                             position_ids=positions, indicator=indicator,
                             llm_embedding=embedding, force_fused_attention=fused_attention)
            return out[:, n + r:].astype(mx.float32)

        velocity = mx.compile(velocity)

        def predict(x, sigma):
            # mflux predicts the velocity from noise (time 0) towards the picture (time 1).
            return x + velocity(x, mx.array([1.0 - sigma])) * sigma

        source = to_tokens(canvas.astype(mx.float32))
        start = mx.array(to_tokens(noise(canvas.shape, seed)))
        keep = None if mask is None else 1.0 - mx.array(mask, dtype=mx.float32).reshape(1, size, 1)
        latent = from_tokens(euler(predict, start, source, schedule, keep, progress), h, w)
        if not np.isfinite(np.array(latent)).all():
            raise RuntimeError("MLX produced non-finite image latents.")
        return latent


def snapback(image, reference, change_threshold, blur, feather, shade_match):
    """ComfyUI's Ideogram46Snapback.execute for one decoded picture.

    image: the decoded [H, W, 3] floats. reference: the original's, from pixels(). Returns floats."""
    import torch
    import torch.nn.functional as F

    image, reference = torch.from_numpy(np.ascontiguousarray(image))[None], torch.from_numpy(reference)[None]
    h, w = reference.shape[1:3]
    if image.shape[1:3] == (h // 32 * 32, w // 32 * 32) != (h, w):
        # generated on the 32 px reference grid: back to the reference size, as Ideogram does before snapback
        image = F.interpolate(image.movedim(-1, 1), size=(h, w), mode="bicubic").movedim(1, -1).clamp(0.0, 1.0)
    if image.shape[1:3] != (h, w):
        return image[0].numpy()
    return comfy_snapback(image[0], reference[0].to(image), None, change_threshold, blur, feather, shade_match).numpy()


def comfy_snapback(image, reference, mask, change_threshold, blur, feather, shade_match):
    """ComfyUI's snapback (comfy_extras/nodes_ideogram4.py), copied unchanged. A test checks it still matches."""
    import scipy.ndimage
    import torch
    from kornia.color import lab_to_rgb, rgb_to_lab
    from kornia.filters import gaussian_blur2d

    # Ideogram's diff snapback: [H, W, 3] images in 0..1, change_threshold on the 0..255 scale
    diff = (image - reference).abs().mean(-1)[None, None] * 255
    if blur > 0:
        k = int(round(blur * 8 + 1)) | 1  # the kernel size OpenCV picks for a float sigma
        diff = gaussian_blur2d(diff, (k, k), (blur, blur), border_type="reflect")
    core = diff[0, 0] >= change_threshold
    if mask is not None:
        core |= mask > 0.5
    if not core.any():
        return reference
    dist = torch.from_numpy(scipy.ndimage.distance_transform_edt((~core).cpu().numpy())).to(image)
    if feather > 0:
        a = (1.0 - dist / feather).clamp(0.0, 1.0)
        a = a * a * (3 - 2 * a)
    else:
        a = core.to(image.dtype)
    if shade_match:
        ring = (dist > 0) & (dist <= max(round(feather), 1))
        if ring.sum() > 50:
            lab = rgb_to_lab(image.movedim(-1, 0)[None])
            shift = (rgb_to_lab(reference.movedim(-1, 0)[None]) - lab)[0][:, ring].mean(-1)
            image = lab_to_rgb(lab + shift[None, :, None, None])[0].movedim(0, -1)
    return torch.lerp(reference, image, a[..., None])
