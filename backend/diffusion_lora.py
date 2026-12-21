"""Apply linear Ideogram diffusion adapters to the BF16 or quantized transformer."""

import json
import math


def unet_aliases(keys):
    """ComfyUI's model_lora_keys_unet for Ideogram 4.6, from the transformer's state-dict keys."""
    aliases = {}
    for key in keys:
        if key.startswith("diffusion_model."):
            if key.endswith(".weight"):
                stem = key[len("diffusion_model."):-len(".weight")]
                aliases["lora_unet_" + stem.replace(".", "_")] = key
                aliases[key[:-len(".weight")]] = key
            else:
                aliases[key] = key
    return aliases


def adapter_patches(path, aliases):
    """Read a linear LoRA as (down, up) pairs, with the scale in up, keyed by the ComfyUI layer each changes."""
    import torch
    from safetensors import safe_open

    pairs = {}
    with safe_open(path, framework="pt", device="cpu") as weights:
        metadata = json.loads((weights.metadata() or {}).get("lora_adapter_metadata", "{}"))
        for key in weights.keys():
            for suffix, part in ((".lora_A.weight", "down"), (".lora_B.weight", "up"),
                                 (".lora_A.default.weight", "down"), (".lora_B.default.weight", "up"),
                                 (".lora_down.weight", "down"), (".lora_up.weight", "up"), (".alpha", "alpha")):
                if key.endswith(suffix):
                    pairs.setdefault(key[:-len(suffix)], {})[part] = weights.get_tensor(key)
                    break
            else:
                raise ValueError(f"Unsupported diffusion LoRA tensor: {key}")
    if not pairs:
        raise ValueError("The adapter contains no diffusion LoRA weights.")

    patches = {}
    split = {}
    for prefix, pair in pairs.items():
        if "up" not in pair or "down" not in pair:
            raise ValueError(f"Incomplete LoRA pair for {prefix}")
        down, up = pair["down"], pair["up"]
        if down.ndim != 2 or up.ndim != 2 or down.shape[0] != up.shape[1]:
            raise ValueError(f"Invalid linear LoRA weights for {prefix}")
        name = prefix.removeprefix("base_model.model.").removeprefix("transformer.")
        rank = down.shape[0]
        patterns = metadata.get("transformer.alpha_pattern", {})
        alpha = pair.get("alpha", patterns.get(name, metadata.get("transformer.lora_alpha", rank)))
        scale = float(alpha) / (math.sqrt(rank) if metadata.get("transformer.use_rslora") else rank)
        up = up * scale
        target = aliases.get(prefix)
        if target is None:
            stem, _, leaf = name.rpartition(".")
            if leaf in ("to_q", "to_k", "to_v") and stem.endswith(".attention"):
                split.setdefault("diffusion_model." + stem + ".qkv", {})[leaf[-1]] = (down, up)
                continue
            target = "diffusion_model." + name.replace(".attention.to_out.0", ".attention.o") + ".weight"
        patches[target.removesuffix(".weight")] = down, up

    # Comfy fuses Q/K/V into one projection. Each independent adapter must
    # contribute only to its own output slice, even when ranks differ.
    for name, group in split.items():
        downs = []
        exemplar = next(iter(group.values()))[1]
        rows = exemplar.shape[0]
        total_rank = sum(up.shape[1] for _, up in group.values())
        combined = exemplar.new_zeros(3 * rows, total_rank)
        offset = 0
        for i, kind in enumerate("qkv"):
            if kind in group:
                down, up = group[kind]
                rank = down.shape[0]
                downs.append(down)
                combined[i * rows:(i + 1) * rows, offset:offset + rank] = up
                offset += rank
        patches[name] = torch.cat(downs), combined
    return patches


def apply_adapter(model, path):
    from comfy.lora import model_lora_keys_unet
    from comfy.weight_adapter import BypassInjectionManager
    from comfy.weight_adapter.lora import LoRAAdapter

    patches = adapter_patches(path, model_lora_keys_unet(model.model, {}))
    manager = BypassInjectionManager()
    for name, (down, up) in patches.items():
        try:
            layer = model.model.get_submodule(name)
        except AttributeError:
            raise ValueError(f"LoRA target does not exist in Ideogram 4.6: {name}") from None
        if (getattr(layer, "in_features", None), getattr(layer, "out_features", None)) != (down.shape[1], up.shape[0]):
            raise ValueError(f"LoRA dimensions do not match {name}")
        adapter = LoRAAdapter.load(name, {name + ".lora_A.weight": down, name + ".lora_B.weight": up}, None, None)
        manager.add_adapter(name + ".weight", adapter, strength=1.0)
    result = model.clone()
    injections = manager.create_injections(result.model)
    if manager.get_hook_count() != len(patches):
        raise ValueError("Could not apply all Ideogram LoRA layers.")
    result.set_injections("diffusion_lora", injections)
    return result
