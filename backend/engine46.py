"""Text generation and reference editing with one Ideogram 4.6 pipeline."""

import json
import math
import os
import platform
import sys
import traceback
import creative_freedom
from job_errors import InferenceError, failure_code
from render_process import CORE, PROJECT, PYTHON, InferenceSession
from verify_weights import WEIGHTS, weight_ready


MODELS = CORE / "models"
USER_LORAS = PROJECT / "app" / "models" / "loras"
MAGIC_PROMPT = WEIGHTS["magic_prompt"]["name"]
VAE = WEIGHTS["vae"]["name"]
PRESET = "V4_6_TURBO_12"
EDIT_SIZES = ("auto", "source", "small", "standard", "original")
MAX_REFERENCES = 50  # The installed Magic Prompt node has 50 ordered image inputs.
LOW_MEMORY_BUDGET = 5 * 1024 ** 3
SMALL_AREA = 512 ** 2


def available_loras():
    return {p.name: p for folder in (MODELS / "loras", USER_LORAS)
            for p in folder.glob("*.safetensors")
            if p.is_file() and p.name != MAGIC_PROMPT}


def has_caption(prompt, editing):
    try:
        caption = json.loads(prompt)
    except ValueError:
        return False
    key, kind = ("instruction_caption", dict) if editing else ("high_level_description", str)
    return isinstance(caption, dict) and isinstance(caption.get(key), kind)


def render_stages(prompt, editing, freedom=creative_freedom.DEFAULT):
    stages = [("loading_model", "Starting renderer"), ("load_encoder", "Loading prompt encoder")]
    if not has_caption(prompt, editing):
        if editing or freedom != "low":
            stages.append(("load_adapter", "Loading Magic Prompt adapter"))
        stages.append(("prepare_instruction", "Preparing image instructions" if editing else "Writing image description"))
    stages.extend([("encode_instruction", "Encoding prompt"), ("load_vae", "Loading image autoencoder")])
    if editing:
        stages.append(("encode_reference", "Preparing output canvas"))
    stages.extend([("load_diffusion", "Loading image model"), ("sampling", "Rendering image"),
                   ("decode", "Decoding image")])
    if editing:
        stages.append(("finish_image", "Finishing image"))
    stages.append(("save", "Saving image"))
    return [{"id": key, "label": label} for key, label in stages]


def weight_names():
    quantized = (WEIGHTS["nvidia_dit"], WEIGHTS["nvidia_encoder"])
    profile = "nvidia" if all(weight_ready(MODELS / f["folder"] / f["name"]) for f in quantized) else "bf16"
    return WEIGHTS[profile + "_dit"]["name"], WEIGHTS[profile + "_encoder"]["name"]


def mlx_available():
    if sys.platform != "darwin" or platform.machine() != "arm64":
        return False
    from mlx_sampler import MLX_PYTHON
    return (MLX_PYTHON.is_file() and weight_names()[0] == WEIGHTS["bf16_dit"]["name"]
            and any(MLX_PYTHON.parents[1].glob("lib/python*/site-packages/mflux/models/ideogram4_6/transformer.py")))


def gpu_budget(free, total):
    gib = 1024 ** 3
    # Keep the tested 5 GiB working set on an 8 GiB GPU. A larger GPU can
    # keep the 6.4 GiB encoder resident for autoregressive prompt writing.
    return min(12 * gib, max(LOW_MEMORY_BUDGET, total - 3 * gib), free - gib // 2)


def check_edit_tokens(sizes, budget, output_size=None):
    # Each input token covers 32x32 pixels. An output token covers 16x16.
    reference_tokens = sum(w * h // 1024 for w, h in sizes)
    if reference_tokens > 20480:
        raise InferenceError("reference_limit", f"These references need {reference_tokens:,} image tokens. "
                             "Ideogram supports 20,480. Use fewer or smaller inputs.")
    w, h = output_size or sizes[0]
    # A 2394x3000 original (2368x2976 on the grid) exhausted the 5 GiB
    # profile in the first diffusion step. Catch that load before Magic Prompt.
    if budget is not None and budget <= LOW_MEMORY_BUDGET and w * h // 256 + reference_tokens >= 34410:
        raise InferenceError("memory_budget", "This canvas and its references reach a workload that ran out of "
                             "memory on the 5 GiB GPU profile. Choose Standard or use smaller inputs.")


def available():
    if not PYTHON.is_file() or not (CORE / "comfy_extras/nodes_ideogram4.py").is_file():
        return False
    dit, encoder = weight_names()
    return all(weight_ready(p) for p in (
        MODELS / "diffusion_models" / dit, MODELS / "text_encoders" / encoder,
        MODELS / "vae" / VAE, MODELS / "loras" / MAGIC_PROMPT,
    ))


def canvas(reference, size="source"):
    from PIL import Image

    with Image.open(reference) as image:
        w, h = image.size
    return canvas_size(w, h, size)


def canvas_size(w, h, size):
    if size == "original":
        if min(w, h) < 256 or max(w, h) > 8192 or w * h > 4096**2 or max(w, h) > 6 * min(w, h):
            raise ValueError(f"Original size {w} × {h} exceeds Ideogram's supported canvas. Choose Standard or Small.")
        return w, h
    area = SMALL_AREA if size == "small" else 768 * 1024
    scale = min(math.sqrt(area / (w * h)), 1536 / max(w, h))
    if size == "source":
        scale = min(1, scale)
    return tuple(max(256, round(edge * scale / 32) * 32) for edge in (w, h))


def content_size(size):
    # In a full redraw, retain placement and proportions without copying the
    # photographic textures of the content references over the style example.
    w, h = size
    scale = min(1, 224 / math.sqrt(w * h))
    return tuple(max(96, round(edge * scale / 32) * 32) for edge in size)


def render_grid(w, h):
    return w // 32 * 32, h // 32 * 32


def upscale_reference_size(grid, factor):
    """Match the render aspect on the 32px grid, near the original resolution."""
    w, h = grid
    units = math.gcd(w // 32, h // 32)
    dx, dy = w // units, h // units
    # For example, 336×448 fits 384×512 without letterboxing. For arbitrary
    # ratios that cannot fit the reference budget, round the axes separately.
    minimum = math.ceil(256 / min(dx, dy))
    maximum = min(1536 // max(dx, dy), math.isqrt((768 * 1024) // (dx * dy)))
    if minimum <= maximum:
        count = min(maximum, max(minimum, round(units / factor)))
        return dx * count, dy * count
    return canvas_size(w / factor, h / factor, "source")


def reference_plan(primary, extras, grid, *, compose=False, style=None, expansion=False, upscale_factor=None):
    """The renderer and retry planner must count exactly the same inputs."""
    if upscale_factor:
        size = upscale_reference_size(grid, upscale_factor)
    elif expansion:
        size = canvas_size(*primary.size, "source")
    else:
        size = canvas(primary) if compose or style is not None else grid
    references = [(primary, size)]
    references.extend((path, canvas(path)) for path in extras)
    if style is not None:
        references = [(path, size if i == style else content_size(size))
                      for i, (path, size) in enumerate(references, 1)]
    return references


def generate(*, prompt, width, height, seed, output_path, on_progress, on_phase, init_image=None,
             reference_images=(), lora=None, history=None, selection=None, session=None, compose=False,
             freedom=creative_freedom.DEFAULT, style_reference=None, expansion=None, steps=12,
             effort="auto", backend="comfy", upscale_factor=None):
    request = dict(prompt=prompt, reference=init_image, extra_references=reference_images, history=history, output=output_path, lora=lora,
                   width=width, height=height, seed=seed, selection=selection, compose=compose,
                   creative_freedom=freedom, style_reference=style_reference, expansion=expansion,
                   steps=steps, effort=effort, backend=backend, upscale_factor=upscale_factor,
                   keep_alive=session is not None)
    return (session or InferenceSession()).request(request, on_progress=on_progress, on_phase=on_phase)


def configure():
    import torch

    sys.path.insert(0, str(CORE))
    from comfy.cli_args import args

    budget = None
    if torch.cuda.is_available():
        free, total = torch.cuda.mem_get_info()
        gib = 1024 ** 3
        budget = gpu_budget(free, total)
        if budget <= 0:
            raise InferenceError("out_of_memory", "Insufficient free GPU memory for Ideogram 4.6.")
        torch.cuda.set_per_process_memory_fraction(budget / total)
        args.reserve_vram = (free - budget) / gib + 1.375
        args.lowvram = True
    elif not torch.backends.mps.is_available():
        args.cpu = True
    args.disable_dynamic_vram = True
    args.disable_async_offload = True
    args.disable_smart_memory = True
    args.disable_all_custom_nodes = True

    import folder_paths
    import nodes
    for kind in ("diffusion_models", "text_encoders", "vae", "loras"):
        folder_paths.add_model_folder_path(kind, str(MODELS / kind), is_default=True)
    return budget


def load_encoder():
    import torch
    import comfy.model_management as mm
    import comfy.sd
    # Override the low-VRAM CPU default for autoregressive decoding.
    return comfy.sd.load_clip(
        ckpt_paths=[str(MODELS / "text_encoders" / weight_names()[1])],
        clip_type=comfy.sd.CLIPType.IDEOGRAM4,
        model_options={"load_device": mm.get_torch_device(), "initial_device": torch.device("cpu"),
                       "offload_device": torch.device("cpu")})


def planned_caption(state, prompt, width, height, write):
    """One-entry, process-local cache for deterministic Low descriptions only."""
    key = prompt, width, height
    if state.get("brief_key") != key:
        state["brief"] = write()
        state["brief_key"] = key
    return state["brief"]


def render(request, budget, state, phase, progress):
    import gc
    import numpy as np
    import torch
    from PIL import Image, ImageOps
    import nodes
    import comfy.model_management as mm
    import comfy.utils
    from comfy.text_encoders.token_stream import stream_generated_tokens
    from comfy_extras.nodes_custom_sampler import BasicGuider, KSamplerSelect, RandomNoise, SamplerCustomAdvanced
    from comfy_extras.nodes_edit_model import ReferenceMultiLatent
    from comfy_extras.nodes_flux import EmptyFlux2LatentImage
    from comfy_extras.nodes_ideogram4 import Ideogram46MagicPrompt, Ideogram46Snapback, Ideogram4Scheduler

    width, height = request["width"], request["height"]
    steps = request.get("steps", 12)
    def load_reference(path, size, *, stretch=False):
        if isinstance(path, Image.Image):
            source = path
        else:
            with Image.open(path) as image:
                source = image.convert("RGB")
        if source.size != size:
            source = (source.resize(size, Image.Resampling.LANCZOS) if stretch else
                      ImageOps.pad(source, size, method=Image.Resampling.LANCZOS))
        pixels = np.asarray(source, dtype=np.float32)
        return torch.from_numpy(pixels).div_(255.0)[None]

    images = {}
    base_size = (width, height)
    expansion = request.get("expansion")
    selected = request.get("selection") is not None and not expansion
    style = request.get("style_reference")
    upscale_factor = request.get("upscale_factor")
    compose = request.get("compose") or style is not None or bool(upscale_factor)
    if request.get("reference"):
        primary = request["reference"]
        if expansion:
            import image_actions
            scene = primary = image_actions.expansion_source(primary, request.get("selection"))
        elif selected:
            from selection import read_selection, context_box, composite
            with Image.open(primary) as image:
                bounds, mask = read_selection(request["selection"], image.size)
                scene = image.convert("RGB")
            crop = context_box(bounds, scene.size)
            # Keep the full scene for compositing only. Sending it as another
            # reference can make Magic Prompt recreate the scene inside the crop.
            primary = scene.crop(crop)
            width, height = canvas_size(*primary.size, "standard")
        width, height = render_grid(width, height)
        references = reference_plan(primary, request.get("extra_references", ()), (width, height),
                                    compose=compose, style=style, expansion=expansion, upscale_factor=upscale_factor)
        check_edit_tokens([size for _, size in references], budget, (width, height))
        # Never introduce padding into an upscale. The output is resized back
        # to the exact requested dimensions after sampling on the grid.
        for i, (path, size) in enumerate(references, 1):
            stretch = i == 1 and (bool(upscale_factor) or (not compose and (selected or base_size != size)))
            images[f"image{i}"] = load_reference(path, size, stretch=stretch)

    def release():
        mm.unload_all_models()
        gc.collect()
        mm.soft_empty_cache()

    with torch.inference_mode():
        dit_name, _ = weight_names()
        phase("load_encoder")
        encoder = state.pop("encoder", None) or load_encoder()
        prompt = request["prompt"]
        structured = has_caption(prompt, bool(images))
        if not structured:
            context = []
            if request.get("history") and not selected:
                context.append("Earlier requests already applied to image 1: " + json.dumps(request["history"], ensure_ascii=False))
            if compose:
                context.append("Create a new composition using the numbered references. Replace the original framing and background as needed.")
            elif len(images) > 1:
                context.append("Image 1 is the canvas. Additional references follow in their numbered order.")
            if context:
                prompt = "\n".join([*context, "Current request: " + prompt])
            # The length of the edit specification is unknown until EOS.
            # Only the count is sent to the UI, never a percentage of the token limit.
            # Text generation writes a brief and then a caption. Report their
            # combined token count across the two calls.
            previous = offset = 0
            def token_progress(ids):
                nonlocal previous, offset
                if len(ids) < previous:
                    offset += previous
                previous = len(ids)
                progress(offset + previous, 0)

            # References always use the stock edit instructions. Only text-to-image
            # switches between Qwen directly, the final caption pass and both passes.
            freedom = request.get("creative_freedom", creative_freedom.DEFAULT)
            if not images and freedom == "low":
                from conversation import decoder
                phase("prepare_instruction")
                prompt = planned_caption(state, prompt, width, height,
                    lambda: creative_freedom.direct(decoder(encoder, request["seed"]), prompt, width, height, token_progress))
            else:
                phase("load_adapter")
                _, writer = nodes.LoraLoader().load_lora(None, encoder, MAGIC_PROMPT, 0, 1)
                phase("prepare_instruction")
                with stream_generated_tokens(token_progress):
                    if not images and freedom == "medium":
                        prompt = creative_freedom.single_pass(writer, prompt, width, height, request["seed"])
                    else:
                        prompt = Ideogram46MagicPrompt.execute(
                            clip=writer, prompt=prompt, seed=request["seed"], width=width, height=height, images=images)[0]
                del writer
                release()
        phase("encode_instruction")
        cond = nodes.CLIPTextEncode().encode(encoder, prompt)[0]
        del encoder
        release()
        phase("load_vae")
        vae = nodes.VAELoader().load_vae(VAE)[0]
        if images:
            phase("encode_reference")
            refs = ReferenceMultiLatent.execute(
                positive=cond, resolution={"resolution": "keep resolution"}, vae=vae, images=images)
            cond, latent = refs[0], refs[2]
            if expansion:
                latent = image_actions.expansion_latent(scene, expansion, (width, height), vae)
            release()
        if not images or compose:
            latent = EmptyFlux2LatentImage.execute(width=width, height=height, batch_size=1)[0]
        phase("load_diffusion")
        sigmas = Ideogram4Scheduler.execute(steps=steps, width=width, height=height,
                                            mu=1.25, std=2.25, alpha=0.25)[0]
        if request.get("backend") == "mlx":
            import mlx_sampler
            sampled = mlx_sampler.sample(MODELS / "diffusion_models" / dit_name, cond, latent,
                                         request["seed"], sigmas, phase, progress)
        else:
            model = nodes.UNETLoader().load_unet(dit_name, "default")[0]
            if request.get("lora"):
                from diffusion_lora import apply_adapter
                path = available_loras().get(request["lora"])
                if path is None:
                    raise ValueError("The selected diffusion LoRA is unavailable.")
                model = apply_adapter(model, path)
            guider = BasicGuider.execute(model, cond)[0]
            comfy.utils.set_progress_bar_enabled(False)
            comfy.utils.set_progress_bar_global_hook(progress)
            phase("sampling")
            progress(0, steps)
            sampled = SamplerCustomAdvanced.execute(
                noise=RandomNoise.execute(noise_seed=request["seed"])[0], guider=guider,
                sampler=KSamplerSelect.execute(sampler_name="euler")[0],
                sigmas=sigmas, latent_image=latent)[0]
            del model, guider
        release()
        phase("decode")
        decoded = nodes.VAEDecode().decode(vae, sampled)[0]
        if images:
            phase("finish_image")
        if images and not selected and not compose and not expansion:
            original = images["image1"] if base_size == (width, height) else load_reference(request["reference"], base_size)
            decoded = Ideogram46Snapback.execute(decoded, original, change_threshold=15,
                                                 blur=8, feather=60, shade_match=True)[0]
        pixels = (decoded[0].float().clamp(0, 1).cpu().numpy() * 255).round().astype(np.uint8)
        result = Image.fromarray(pixels)
        if selected:
            result = composite(scene, result, crop, bounds, mask)
        elif expansion:
            result = image_actions.finish_expansion(scene, result, expansion)
        elif images and result.size != base_size:
            result = result.resize(base_size, Image.Resampling.LANCZOS)
        phase("save")
        result.save(request["output"])
        return json.loads(prompt)


def infer(output):
    def send(*event):
        print(json.dumps(event), file=output, flush=True)

    def phase(key):
        send("phase", key)

    def progress(step, total, *unused, **kwargs):
        send("progress", int(step), int(total))

    state = {}
    configured = False
    try:
        for line in sys.stdin:
            request = json.loads(line)
            if request.get("operation") != "talk" or request.get("effort") != "thinking":
                state.pop("thinking", None)
            if request.get("operation") == "upscale":
                import image_actions
                send("result", image_actions.upscale(request, phase, progress))
                break
            if not configured:
                budget = configure()
                configured = True
            if request.get("operation") != "talk":
                result = render(request, budget, state, phase, progress)
                if not request.get("keep_alive"):
                    send("result", result)
                    break
                import gc
                import comfy.model_management as mm
                import comfy.utils
                comfy.utils.set_progress_bar_global_hook(None)
                mm.unload_all_models()
                gc.collect()
                mm.soft_empty_cache()
                send("result", result)
                continue
            import torch
            from conversation import decoder, respond
            with torch.inference_mode():
                if "encoder" not in state:
                    phase("load_encoder")
                    state["encoder"] = load_encoder()

                def deliberate(*args, **kwargs):
                    import thinking
                    if "thinking" not in state:
                        import comfy.model_management as mm
                        mm.unload_all_models()
                        mm.soft_empty_cache()
                        state["thinking"] = thinking.load()
                    writer = decoder(state["thinking"], request["seed"], deliberate=True,
                                     heartbeat=lambda count: progress(count, 0))
                    return writer(*args, **kwargs)

                result = respond(state["encoder"], request, phase, lambda text: send("text", text),
                                 writer=deliberate if request.get("effort") == "thinking" else None)
                send("result", result)
    except Exception as exc:
        send("error", failure_code(exc), str(exc) or type(exc).__name__)
        traceback.print_exc()


def main():
    # Reserve a private copy of the protocol pipe. Library prints, native stdout
    # writes and tracebacks go to the launcher's diagnostic stream instead.
    with os.fdopen(os.dup(sys.stdout.fileno()), "w", encoding="utf-8") as output:
        os.dup2(sys.stderr.fileno(), sys.stdout.fileno())
        infer(output)


if __name__ == "__main__":
    main()
