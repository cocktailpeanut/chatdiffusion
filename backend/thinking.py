"""Read the pinned MLX affine Q4 checkpoint into the existing Qwen3-VL runtime."""
from optional_models import DIRECTORY, THINKING

# Qwen3-VL tokenizer control tokens. Only a completed answer may be published.
END_THINK = 151668


def answer_ids(ids):
    try:
        start = ids.index(END_THINK) + 1
    except ValueError:
        return []
    return ids[start:]


def unpack(weight, scales, biases):
    import torch
    # Eight low-to-high nibbles per uint32, one scale and offset per 64 values.
    if weight.dtype != torch.uint32 or scales.shape != biases.shape or weight.shape != (*scales.shape[:-1], scales.shape[-1] * 8):
        raise ValueError("Invalid Thinking Q4 group shape.")
    packed = weight.view(torch.uint8)
    values = torch.stack((packed & 15, packed >> 4), dim=-1).view(*scales.shape, 64)
    return torch.addcmul(biases.unsqueeze(-1), values.to(scales.dtype), scales.unsqueeze(-1)).flatten(-2)


def state_dict(folder):
    import torch
    from comfy.quant_ops import TensorWiseINT8Layout
    from safetensors import safe_open

    weights = {}
    compact = torch.cuda.is_available() and torch.cuda.get_device_capability() >= (7, 5)
    metadata = torch.tensor(list(b'{"format":"int8_tensorwise"}'), dtype=torch.uint8)
    for spec in THINKING:
        with safe_open(folder / spec.name, framework="pt", device="cpu", backend="pread") as shard:
            keys = set(shard.keys())
            for key in sorted(keys):
                if key.endswith((".scales", ".biases")):
                    continue
                value = shard.get_tensor(key)
                stem = key.removesuffix(".weight")
                if key == "vision_tower.patch_embed.proj.weight":
                    value = value.permute(0, 4, 1, 2, 3).contiguous()
                target = (key.replace("language_model.model.", "model.language_model.")
                          .replace("language_model.lm_head.", "lm_head.").replace("vision_tower.", "model.visual."))
                if stem + ".scales" in keys:
                    # Keep linear projections resident on CUDA using Comfy's own
                    # INT8 layout. Unpack one layer at a time, never the entire model.
                    linear = compact and ".layers." in target
                    device = "cuda" if linear else "cpu"
                    value = unpack(value.to(device), shard.get_tensor(stem + ".scales").to(device),
                                   shard.get_tensor(stem + ".biases").to(device))
                    if linear:
                        value, params = TensorWiseINT8Layout.quantize(value, scale="recalculate")
                        prefix = target.removesuffix("weight")
                        weights[prefix + "comfy_quant"] = metadata
                        weights[prefix + "weight_scale"] = params.scale.cpu()
                        value = value.cpu()
                weights[target] = value
    return weights


def load(folder=DIRECTORY):
    import torch
    import comfy.sd
    import comfy.model_management as mm

    return comfy.sd.load_text_encoder_state_dicts(
        state_dicts=[state_dict(folder)], clip_type=comfy.sd.CLIPType.IDEOGRAM4,
        model_options={"load_device": mm.get_torch_device(), "initial_device": torch.device("cpu"),
                       "offload_device": torch.device("cpu")})
