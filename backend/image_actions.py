"""Post-generation actions for saved images. All outputs use new library IDs."""
import json
import math
import secrets
from pathlib import Path

from PIL import Image

import conversation
import engine46
from selection import rectangle_bounds


NATURAL_MODELS = {scale: engine46.WEIGHTS[f"swinir_{scale}x"] for scale in (2, 4)}
UPSCALE_STAGES = [{"id": "loading_model", "label": "Loading SwinIR"},
                  {"id": "upscale", "label": "Upscaling tiles"},
                  {"id": "save", "label": "Saving image"}]
# A fixed reference edit avoids a second prompt-writing model pass and keeps
# unrelated conversation instructions out of a one-click enlargement.
CREATIVE_UPSCALE = json.dumps({"instruction_caption": {
    "high_level_instruction": "Upscale image 1, sharpening fine details without changing the content, style or composition.",
    "content_change_instructions": [{"type": "upscale", "desc": "Restore fine detail with crisp, precise edges, preserving the original texture."}],
    "content_that_stay_the_same": [{"type": "layout_reference", "desc": "Keep the same composition, shapes, positions, objects and text as in image 1."}],
    "style_change_instructions": [],
    "style_that_stay_the_same": [{"type": "style_reference", "desc": "Keep the same style, lighting, contrast and colors as in image 1."}],
}})
SIDES = ("left", "top", "right", "bottom")


def natural_model(factor):
    spec = NATURAL_MODELS[factor]
    return engine46.MODELS / spec["folder"] / spec["name"]


def upscale_ready(factor):
    return engine46.weight_ready(natural_model(factor), NATURAL_MODELS[factor]["sha256"])


def upscale_size(size, factor, mode="natural"):
    if type(factor) is not int or factor not in (2, 4):
        raise ValueError("Choose 2× or 4×.")
    w, h = (n * factor for n in size)
    if mode == "creative":
        try:
            return engine46.canvas_size(w, h, "original")
        except ValueError:
            raise ValueError("Creative requires a canvas of 256–8192 pixels per edge, up to 16 MP and 6:1. Try Natural or a different scale.") from None
    if mode != "natural":
        raise ValueError("Choose natural or creative upscaling.")
    if w * h > 8192**2 or max(w, h) > 16384:
        raise ValueError("Upscaled images can be at most 64 MP and 16,384 pixels per side. Try a smaller scale.")
    return w, h


def upscale(request, phase, progress):
    """Run the native-scale SwinIR network on overlapping tiles in FP32."""
    import numpy as np
    import torch
    from spandrel import ModelLoader

    factor = request["factor"]
    if not upscale_ready(factor):
        raise ValueError(f"Missing or invalid SwinIR {factor}× weights. Run Install in Pinokio.")
    device = torch.device("cuda" if torch.cuda.is_available() else
                          "mps" if torch.backends.mps.is_available() else "cpu")
    path = natural_model(factor)
    state = torch.load(path, map_location="cpu", weights_only=True)
    model = ModelLoader().load_from_state_dict(state).eval().to(device)
    if model.scale != factor:
        raise ValueError("The SwinIR checkpoint does not match the requested scale.")
    with Image.open(request["reference"]) as image:
        source = image.convert("RGB")

    def render(crop):
        tensor = torch.from_numpy(np.array(crop)).movedim(-1, 0).float().div_(255).unsqueeze(0)
        out = model(tensor.to(device))[0].movedim(0, -1).clamp_(0, 1)
        return Image.fromarray(out.mul_(255).round_().byte().cpu().numpy())

    phase("upscale")
    with torch.inference_mode():
        result = upscale_tiles(source, factor, render, progress)
    phase("save")
    result.save(request["output"])
    return {"model": path.name}


def upscale_tiles(source, factor, render, progress):
    result = Image.new("RGB", upscale_size(source.size, factor))
    # Keep tile origins and context aligned to SwinIR's 8-pixel windows.
    tile, border = 256, 40
    total = math.ceil(source.width / tile) * math.ceil(source.height / tile)
    done = 0
    for y in range(0, source.height, tile):
        for x in range(0, source.width, tile):
            x0, y0 = max(0, x-border), max(0, y-border)
            x1, y1 = min(x+tile, source.width), min(y+tile, source.height)
            crop = source.crop((x0, y0, min(x1+border, source.width), min(y1+border, source.height)))
            patch = render(crop)
            if patch.size != (crop.width * factor, crop.height * factor):
                raise ValueError("Unexpected SwinIR tile dimensions.")
            patch = patch.crop(((x-x0)*factor, (y-y0)*factor, (x1-x0)*factor, (y1-y0)*factor))
            result.paste(patch, (x*factor, y*factor))
            done += 1
            progress(done, total)
    return result


def expanded_size(size, margins):
    if (not isinstance(margins, dict) or set(margins) != set(SIDES) or
            any(type(n) is not int or not 0 <= n <= 8192 for n in margins.values()) or not any(margins.values())):
        raise ValueError("Drag an edge outward or enter a positive margin in whole pixels.")
    w = size[0] + margins["left"] + margins["right"]
    h = size[1] + margins["top"] + margins["bottom"]
    if w * h > 4096**2 or min(w, h) < 256 or max(w, h) > 8192 or max(w, h) > 6 * min(w, h):
        raise ValueError("Choose a canvas up to 16 MP, 256–8192 pixels per edge and at most 6:1.")
    return w, h


def expansion_source(path, selection=None):
    """Use exactly the same pixels for conditioning, sampling and the final paste."""
    with Image.open(path) as image:
        if selection is not None:
            image = image.crop(rectangle_bounds(selection, image.size))
        return image.convert("RGB")


def expansion_latent(source, margins, grid, vae):
    """Keep the image interior in the sampler while denoising every new pixel.

    The reference encoder sees the original photo. No placeholder border is
    shown to the captioner or used as an editing reference.
    """
    import numpy as np
    import torch

    frame, mask = expansion_canvas(source, margins, grid)
    pixels = torch.from_numpy(np.asarray(frame, dtype=np.float32)).div_(255)[None]
    return {"samples": vae.encode(pixels), "noise_mask": torch.from_numpy(mask)[None]}


def expansion_canvas(source, margins, grid):
    """The edge-extended frame to encode and the [H, W] noise mask over it, both at the render grid."""
    import numpy as np
    from PIL import ImageDraw, ImageFilter

    target = expanded_size(source.size, margins)
    l, t, r, b = (margins[k] for k in SIDES)
    frame = Image.fromarray(np.pad(np.asarray(source), ((t,b), (l,r), (0,0)), mode="edge"))
    frame = frame.resize(grid, Image.Resampling.LANCZOS)
    # A small overlap lets the model draw across the seam. The original
    # pixels are restored losslessly after decoding.
    mask = Image.new("L", target, 255)
    overlap = min(20, min(source.size) // 4)
    box = (l + (overlap if l else 0), t + (overlap if t else 0),
           l + source.width - 1 - (overlap if r else 0), t + source.height - 1 - (overlap if b else 0))
    ImageDraw.Draw(mask).rectangle(box, fill=0)
    mask = mask.filter(ImageFilter.GaussianBlur(7)).resize(grid, Image.Resampling.BILINEAR)
    return frame, np.array(mask).astype(np.float32) / 255


def expansion_prompt(margins, prompt):
    edges = " and ".join(side for side in SIDES if margins[side])
    return f"Zoom out and extend image 1 beyond its {edges} edges. {prompt}".strip()


def finish_expansion(source, rendered, margins):
    size = expanded_size(source.size, margins)
    if rendered.size != size:
        rendered = rendered.resize(size, Image.Resampling.LANCZOS)
    rendered.paste(source, (margins["left"], margins["top"]))
    return rendered


def can_vary(item):
    return (item.get("engine") == "ideogram4.6" and bool(item.get("image"))
            and item.get("action", "generate") in ("generate", "edit")
            and item.get("edit_method") not in ("selection", "expand", "upscale")
            and (isinstance(item.get("instruction_caption"), dict) if item.get("init_image") else
                 isinstance(item.get("caption"), dict) and isinstance(item["caption"].get("high_level_description"), str)))


def variant(item):
    """Replay the exact saved conditioning, with a fresh noise seed and a sibling branch."""
    if not can_vary(item):
        raise ValueError("Variations require an image with a saved full-image caption.")
    source = item["id"]
    meta = dict(item.get("meta") or {}, variation_of=source)
    if not meta.get("parent"):
        meta.setdefault("variant_root", source)
    base = item.get("init_image")
    caption = {"instruction_caption": item["instruction_caption"]} if base else item["caption"]
    prompt = json.dumps(caption, ensure_ascii=False, separators=(",", ":"))
    if not engine46.has_caption(prompt, bool(base)):
        raise ValueError("The saved image description is incomplete.")
    return dict(instruction=prompt, width=item["width"], height=item["height"], lora=item.get("lora"),
                init_image=base, reference_images=item.get("reference_images") or
                ([item["reference_image"]] if item.get("reference_image") else []),
                edit_size=item.get("edit_size") or "original", meta=meta)


def fresh_seed(excluded):
    while True:
        seed = secrets.randbits(48)
        if seed not in excluded:
            return seed


def source_image(directory, image_id):
    if not isinstance(image_id, str) or not conversation.ID.fullmatch(image_id):
        raise ValueError("Choose an existing image.")
    filename = image_id + ".png"
    path = Path(directory) / filename
    if not path.is_file():
        raise ValueError("The original image is unavailable.")
    with Image.open(path) as image:
        size = image.size
    return filename, size


def requests_for(directory, route, body):
    """Validate the entire batch before admitting any of it to the queue."""
    image_id = body.get("image_id")
    filename, size = source_image(directory, image_id)
    item = next(conversation.ancestors(directory, image_id), None)
    parent = body.get("parent")
    branch = (conversation.branch_parent(directory, parent)
              if item and parent != image_id and route != "/upscale" else None)
    if route == "/variations":
        count = body.get("count", 1 if "seed" in body else 2)
        if type(count) is not int or count not in (1, 2, 4):
            raise ValueError("Choose one seeded variation or 2 or 4 random variations.")
        if count == 1:
            seed = body.get("seed")
            if type(seed) is not int or not 0 <= seed < 2**53:
                raise ValueError("Enter a whole-number seed from 0 to 9007199254740991.")
        if not item or (item.get("width"), item.get("height")) != size:
            raise ValueError("Variations require a saved result with its original dimensions.")
        settings = variant(item)
        if branch:
            settings["meta"]["parent"] = branch
            settings["meta"].pop("variant_root", None)
        base, extras = settings["init_image"], settings["reference_images"]
        for name in ([base] if base else []) + extras:
            if not isinstance(name, str) or not conversation.PHOTO.fullmatch(name) or not (Path(directory) / name).is_file():
                raise ValueError("A reference for this variation is missing.")
        if settings["lora"] and settings["lora"] not in engine46.available_loras():
            raise ValueError("The original LoRA is unavailable.")
        if base:
            settings.update(edit_method="compose" if item.get("edit_method") == "compose" else "edit")
        elif item.get("creative_freedom"):
            settings.update(creative_freedom=item["creative_freedom"])
        settings.update(action=item.get("action") or ("edit" if base else "generate"),
                        stages=engine46.render_stages(settings["instruction"], bool(base)), variation=True)
        if count == 1:
            return [dict(settings, seed=seed)]
        excluded = {item.get("seed")}
        batch = []
        for _ in range(count):
            seed = fresh_seed(excluded)
            excluded.add(seed)
            batch.append(dict(settings, seed=seed))
        return batch

    # An upscale appends to the conversation. Its input can be an older image.
    if item and route == "/upscale":
        parent = parent or image_id
    elif item:
        parent = branch or image_id
    if parent is not None and not item and not next(conversation.ancestors(directory, parent), None):
        raise ValueError("Previous turn not found.")
    meta = dict(parent=parent, attachments=[] if item else [filename], edit=True)
    settings = dict(init_image=filename, reference_images=[], meta=meta, lora=None, edit_size="original")
    if route == "/upscale":
        factor = body.get("factor")
        mode = body.get("upscale_mode", "natural")
        w, h = upscale_size(size, factor, mode)
        # The label is the app's name for this button's action. Nobody typed it.
        meta.update(message=f"{mode.capitalize()} upscale {factor}×", command="upscale")
        settings.update(action="upscale", edit_method="upscale", upscale_mode=mode,
                        width=w, height=h, factor=factor)
        if mode == "creative":
            if not engine46.available():
                raise ValueError("Creative upscaling requires Ideogram. Run Install in Pinokio.")
            settings.update(engine="ideogram4.6", instruction=CREATIVE_UPSCALE, seed=fresh_seed(set()),
                            stages=engine46.render_stages(CREATIVE_UPSCALE, True))
        else:
            if not upscale_ready(factor):
                raise ValueError(f"Missing or invalid SwinIR {factor}× weights. Run Install in Pinokio.")
            settings.update(engine="swinir", stages=UPSCALE_STAGES)
        return [settings]

    selection = body.get("selection")
    if selection is not None:
        bounds = rectangle_bounds(selection, size)
        size = selection["width"], selection["height"]
        settings.update(selection=selection, selection_bounds=bounds)
    margins = body.get("margins")
    w, h = expanded_size(size, margins)
    prompt = body.get("message", "")
    if not isinstance(prompt, str) or len(prompt) > 16000:
        raise ValueError("Describe the new area in up to 16,000 characters.")
    meta["message"] = prompt.strip() or ("Expand selection" if selection else "Expand canvas")
    if not prompt.strip():
        meta["command"] = "expand"
    instruction = expansion_prompt(margins, prompt.strip())
    return [dict(settings, action="edit", edit_method="expand", expansion=margins,
                 instruction=instruction, stages=engine46.render_stages(instruction, True),
                 seed=fresh_seed(set()), width=w, height=h)]
