"""Qwen3-VL on MLX for the Apple Silicon worker.

`Qwen` answers the calls the app makes on ComfyUI's text model (tokenize, generate, decode and the
token stream), so conversation.py runs unchanged on either runtime. The Magic Prompt functions repeat
ComfyUI's Ideogram46MagicPrompt node. As in ComfyUI, the writer is the chat Qwen with Ideogram's Magic
Prompt LoRA added while it writes.
"""
import ast
import json
import math
import re
from contextlib import contextmanager
from io import BytesIO
from pathlib import Path

PICTURE = "<|vision_start|><|image_pad|><|vision_end|>"
# <|endoftext|> and <|im_end|>, the tokens ComfyUI stops Qwen3-VL at.
STOP = (151643, 151645)
MANIFEST = json.loads(Path(__file__).with_name("mlx_models.json").read_text(encoding="utf-8"))
ROOT = Path(__file__).resolve().parents[1] / "edit-runtime" / "mlx-models"


def folder(key):
    return ROOT / MANIFEST[key]["folder"]


# ComfyUI's Qwen3-VL picture bounds (comfy/text_encoders/qwen_vl.py process_qwen2vl_images defaults).
MIN_PIXELS, MAX_PIXELS = 3136, 12845056


def smart_resize(height, width, factor, min_pixels, max_pixels):
    # the Qwen2-VL processor's target size: multiples of factor, pixel count within [min_pixels, max_pixels]
    h_bar = round(height / factor) * factor
    w_bar = round(width / factor) * factor
    if h_bar * w_bar > max_pixels:
        beta = math.sqrt((height * width) / max_pixels)
        h_bar = max(factor, math.floor(height / beta / factor) * factor)
        w_bar = max(factor, math.floor(width / beta / factor) * factor)
    elif h_bar * w_bar < min_pixels:
        beta = math.sqrt(min_pixels / (height * width))
        h_bar = math.ceil(height * beta / factor) * factor
        w_bar = math.ceil(width * beta / factor) * factor
    return h_bar, w_bar


def comfy_pixels(image):
    """A picture as ComfyUI's Qwen3-VL reads it: [1, H, W, 3] floats from 8-bit pixels, resized bilinearly to
    its smart_resize grid in process_qwen2vl_images. Returned as [3, h, w], so mlx-vlm's processor, which skips
    a picture already at its grid size and leaves floats unscaled, only normalizes and patchifies it."""
    import numpy as np
    import torch
    import torch.nn.functional as F
    from PIL import Image

    if isinstance(image, Image.Image):
        image = torch.from_numpy(np.array(image.convert("RGB"), dtype=np.float32)).div_(255.0)[None]
    image = image[..., :3].float().cpu()
    _, height, width, _ = image.shape
    h_bar, w_bar = smart_resize(height, width, 32, MIN_PIXELS, MAX_PIXELS)
    resized = F.interpolate(image.permute(0, 3, 1, 2), size=(h_bar, w_bar), mode="bilinear", align_corners=False)
    return resized[0].numpy()


def comfy_sampler(temperature, top_k, top_p, min_p=0.0):
    """ComfyUI's token draw (comfy/text_encoders/llama.py processed_probs and sample_token): divide by the
    temperature, keep the top_k, drop what min_p removes, keep the top_p nucleus of those, then draw.
    mlx-vlm's own sampler runs top_p first, on the whole vocabulary before the temperature."""
    import mlx.core as mx

    def filtered(logits):
        logits = logits.astype(mx.float32)
        if temperature != 1.0:
            logits = logits / temperature
        indices = None
        if top_k > 0:
            k = min(top_k, logits.shape[-1])
            indices = mx.argpartition(-logits, kth=k - 1, axis=-1)[..., :k]
            logits = mx.take_along_axis(logits, indices, axis=-1)
        if min_p > 0.0:
            probs = mx.softmax(logits, axis=-1)
            logits = mx.where(probs < min_p * probs.max(axis=-1, keepdims=True), -mx.inf, logits)
        if top_p < 1.0:
            order = mx.argsort(-logits, axis=-1)
            cumulative = mx.cumsum(mx.softmax(mx.take_along_axis(logits, order, axis=-1), axis=-1), axis=-1)
            # A token goes once the tokens before it reach top_p. The most likely token always stays.
            remove = mx.concatenate([mx.zeros_like(cumulative[..., :1]), cumulative[..., :-1]], axis=-1) >= top_p
            remove = mx.take_along_axis(remove, mx.argsort(order, axis=-1), axis=-1)
            logits = mx.where(remove, -mx.inf, logits)
        return logits, indices

    def sample(logprobs):
        # log-probabilities differ from logits by a constant, which none of these steps depends on.
        logits, indices = filtered(logprobs)
        choice = mx.random.categorical(logits, axis=-1)
        return choice if indices is None else mx.take_along_axis(indices, choice[..., None], axis=-1)[..., 0]

    sample.filtered = filtered
    return sample


def qwen_processor(source, eos_token_ids=None):
    """mlx-vlm's processor for a Qwen3-VL folder, reading pictures within ComfyUI's pixel bounds."""
    from mlx_vlm.utils import get_model_and_args, load_config, load_image_processor, load_processor

    # Importing the model's module registers mlx-vlm's processor. transformers' own needs torchvision.
    get_model_and_args(load_config(Path(source)))
    processor = load_processor(Path(source), True, eos_token_ids=eos_token_ids)
    image_processor = load_image_processor(Path(source))
    if image_processor is not None:
        processor.image_processor = image_processor
    # So a picture comfy_pixels sized is already on the processor's grid. Its size reads these two.
    processor.image_processor.min_pixels, processor.image_processor.max_pixels = MIN_PIXELS, MAX_PIXELS
    return processor


class Qwen:
    """A Qwen3-VL checkpoint on mlx-vlm with ComfyUI's text-generation interface.

    processor: a folder with the tokenizer and image processor files, when the checkpoint's own folder
    holds only its weights and configuration (the Thinking download). Every copy uses the same tokenizer.
    """

    def __init__(self, path, processor=None):
        from mlx_vlm.utils import load_model

        # mlx_vlm.load for a local folder, with the processor read from its own folder.
        self.path = Path(path)
        self.model = load_model(self.path)
        self.processor = qwen_processor(processor or path, getattr(self.model.config, "eos_token_id", None))
        if hasattr(self.model, "attach_processor"):
            self.model.attach_processor(self.processor)
        self.listener = None

    @contextmanager
    def adapter(self, layers):
        """Add a LoRA's layers (from read_adapter) while the block runs, the way ComfyUI's LoraLoader adds
        Ideogram's Magic Prompt LoRA to the one Qwen it keeps. The model's own weights never change."""
        from mlx.utils import tree_unflatten
        from mlx_image import low_rank

        modules = dict(self.model.named_modules())
        missing = sorted(set(layers) - set(modules))
        if missing:
            raise ValueError(f"The Magic Prompt LoRA does not match this Qwen: {missing[0]}")
        self.model.update_modules(tree_unflatten(
            [(name, low_rank(modules[name], down, up)) for name, (down, up) in layers.items()]))
        try:
            yield self
        finally:
            self.model.update_modules(tree_unflatten([(name, modules[name]) for name in layers]))

    @contextmanager
    def stream_generated_tokens(self, callback):
        """Report the ids generated so far after each token, like ComfyUI's token stream."""
        previous, self.listener = self.listener, callback
        try:
            yield
        finally:
            self.listener = previous

    def tokenize(self, text, images=(), *, skip_template=False, system_prompt=None, **unused):
        images = [comfy_pixels(image) for image in images]
        if not skip_template:
            # ComfyUI's Qwen3-VL template: the pictures open the user turn.
            system = f"<|im_start|>system\n{system_prompt}<|im_end|>\n" if system_prompt else ""
            text = f"{system}<|im_start|>user\n{PICTURE * len(images)}{text}<|im_end|>\n<|im_start|>assistant\n"
        return {"prompt": text, "images": images}

    def generate(self, tokens, do_sample=True, max_length=256, temperature=1.0, top_k=50, top_p=0.95, min_p=0.0,
                 repetition_penalty=1.0, seed=None, presence_penalty=0.0, **unused):
        """ComfyUI's CLIP.generate: greedy unless sampling with a temperature, stopping at STOP."""
        import mlx.core as mx
        from mlx_vlm.generate import stream_generate

        if repetition_penalty != 1.0 or presence_penalty != 0.0:
            raise NotImplementedError("The MLX Qwen does not apply ComfyUI's repetition or presence penalty.")
        if do_sample and temperature != 0.0:
            mx.random.seed(42 if seed is None else seed)
            sampler = comfy_sampler(temperature, top_k, top_p, min_p)
        else:
            def sampler(logprobs):
                return mx.argmax(logprobs, axis=-1)
        ids = []
        for step in stream_generate(self.model, self.processor, tokens["prompt"], image=tokens["images"] or None,
                                    max_tokens=max_length, sampler=sampler):
            if step.token in STOP:
                break
            ids.append(step.token)
            if self.listener:
                self.listener(list(ids))
        return ids

    def decode(self, ids, skip_special_tokens=True):
        return self.processor.tokenizer.decode(ids, skip_special_tokens=skip_special_tokens)


# ---- Magic Prompt, as ComfyUI's comfy_extras/nodes_ideogram4.py writes it ------------------------

# Key orders of the captions the image model was trained on. The writer sometimes uses another order.
ELEMENT_KEYS = ("type", "text", "desc", "color_palette")
INSTRUCTION_KEYS = ("high_level_instruction", "content_change_instructions", "content_that_stay_the_same",
                    "style_change_instructions", "style_that_stay_the_same")


def read_adapter(path):
    """ComfyUI's Qwen3-VL LoRA file as {mlx-vlm layer: (down, up × alpha / rank)}, in BF16."""
    import mlx.core as mx

    tensors = mx.load(str(path))
    layers = {}
    for key, down in tensors.items():
        if not key.endswith(".lora_A.weight"):
            continue
        stem = key.removesuffix(".lora_A.weight")
        alpha = tensors.get(stem + ".alpha")
        scale = alpha.item() / down.shape[0] if alpha is not None else 1.0
        name = (stem.replace("text_encoders.transformer.model.", "language_model.model.")
                .replace("text_encoders.transformer.visual.", "vision_tower."))
        layers[name] = down.astype(mx.bfloat16), (tensors[stem + ".lora_B.weight"].astype(mx.float32) * scale).astype(mx.bfloat16)
    mx.eval(layers)
    return layers


class Ideogram:
    """The names creative_freedom.single_pass reads from ComfyUI's Ideogram module.

    The system prompts the Magic Prompt LoRA was trained with are read from the installed ComfyUI node
    (comfy_extras/nodes_ideogram4.py), so both runtimes send the same text. The file is parsed, not imported:
    importing it would load ComfyUI.
    """

    ELEMENT_KEYS = ELEMENT_KEYS
    PROMPTS = ("MAGIC_PROMPT_T2I_BRIEF", "MAGIC_PROMPT_T2I_CAPTION", "MAGIC_PROMPT_EDIT")

    def __init__(self, node):
        found = {}
        for statement in ast.parse(Path(node).read_text(encoding="utf-8")).body:
            if isinstance(statement, ast.Assign) and len(statement.targets) == 1:
                name = getattr(statement.targets[0], "id", None)
                if name in self.PROMPTS:
                    found[name] = ast.literal_eval(statement.value)
        for name in self.PROMPTS:
            if not isinstance(found.get(name), str):
                raise RuntimeError(f"{node} does not define {name}. Update ChatDiffusion's ComfyUI.")
            setattr(self, name, found[name])

    # ComfyUI's two helpers, copied unchanged. test_mac_parity checks they still match.
    @staticmethod
    def magic_prompt_aspect_ratio(width, height):
        # lowest terms, clamped to 1:6..6:1 as in training
        if width > 6 * height:
            return "6:1"
        if height > 6 * width:
            return "1:6"
        d = math.gcd(width, height)
        return "{}:{}".format(width // d, height // d)

    @staticmethod
    def extract_first_json_object(text: str) -> dict | None:
        decoder = json.JSONDecoder()
        for match in re.finditer(r"\{", text):
            try:
                data, _ = decoder.raw_decode(text, match.start())
            except json.JSONDecodeError:
                continue
            return data
        return None


def magic_prompt_reference(image):
    """Training shrank references to at most 1024 px on the long side and re-encoded them as JPEG at quality 90."""
    from PIL import Image

    if max(image.size) <= 1024:
        return image
    image = image.copy()
    image.thumbnail((1024, 1024))
    buffer = BytesIO()
    image.save(buffer, format="JPEG", quality=90)
    with Image.open(buffer) as encoded:
        return encoded.convert("RGB")


def magic_prompt(writer, ideogram, prompt, seed, width, height, images=()):
    """Ideogram46MagicPrompt.execute: an edit caption from the pictures, or a brief and then a caption."""

    def generate(system_prompt, text, references):
        tokens = writer.tokenize(text, images=references, system_prompt=system_prompt, min_length=1)
        out = writer.decode(writer.generate(tokens, do_sample=True, max_length=2048, temperature=0.7,
                                            top_k=20, top_p=0.8, seed=seed)).strip()
        data = ideogram.extract_first_json_object(out)
        if data is None:
            raise ValueError("The magic prompt returned no valid JSON, try another seed or a higher max_length: "
                             + out[:500])
        return data

    if images:
        ratios = "\n".join(f"  image {i}: {ideogram.magic_prompt_aspect_ratio(*im.size)}"
                           for i, im in enumerate(images, start=1))
        out = generate(ideogram.MAGIC_PROMPT_EDIT, f"REFERENCE IMAGE ASPECT RATIOS:\n{ratios}\n\nUSER PROMPT:\n{prompt}",
                       [magic_prompt_reference(im) for im in images])
        instruction = out["instruction_caption"]  # target_canvas is not read. The latent sets the output size.
        caption = {"instruction_caption": {
            k: [{e: entry[e] for e in ("type", "desc") if e in entry} for entry in instruction[k]]
            if isinstance(instruction[k], list) else instruction[k]
            for k in INSTRUCTION_KEYS if k in instruction}}
    else:
        ratio = ideogram.magic_prompt_aspect_ratio(width, height)
        brief = generate(ideogram.MAGIC_PROMPT_T2I_BRIEF, f"Aspect ratio: {ratio}\nPrompt: {prompt}", [])["prompt"]
        caption = generate(ideogram.MAGIC_PROMPT_T2I_CAPTION, f"Aspect ratio: {ratio}\nPrompt: {brief}", [])
        caption.pop("aspect_ratio", None)
        composition = caption.get("compositional_deconstruction", {})
        if "elements" in composition:
            composition["elements"] = [{k: e[k] for k in [*ELEMENT_KEYS, *e] if k in e and k != "bbox"}
                                       for e in composition["elements"]]
    return json.dumps(caption, ensure_ascii=False, separators=(",", ":"))
