"""Text generation and reference editing with one Ideogram 4.6 pipeline."""

import json
import math
import os
import sys
from contextlib import contextmanager, nullcontext

import creative_freedom
from job_errors import InferenceError
from render_process import CORE, PROJECT, PYTHON, InferenceSession
from verify_weights import WEIGHTS, weight_ready


MODELS = CORE / "models"
USER_LORAS = PROJECT / "app" / "models" / "loras"
MAGIC_PROMPT = WEIGHTS["magic_prompt"]["name"]
VAE = WEIGHTS["vae"]["name"]
PRESET = "V4_6_TURBO_12"
EDIT_SIZES = ("auto", "source", "small", "standard", "original")
MAX_REFERENCES = 50  # The installed Magic Prompt node has 50 ordered image inputs.
SMALL_AREA = 512 ** 2
# The composer's largest canvas, 1:1 at Large. By default a larger picture is edited at this area:
# sampling time grows faster than the pixel count, and an upscaled picture or a phone photo has many times more.
LARGE_AREA = 1536 ** 2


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


def render_stages(prompt, editing):
    stages = [("loading_model", "Starting renderer"), ("load_encoder", "Loading prompt encoder")]
    if not has_caption(prompt, editing):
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


def runtime():
    """mlx: the Apple Silicon worker (mac_engine.py) on macOS 14 or newer. comfy: this worker, everywhere else."""
    from mlx_runtime import supported
    return "mlx" if supported() else "comfy"


def mlx_available():
    return runtime() == "mlx" and available()


def check_edit_tokens(sizes):
    # Each input token covers 32x32 pixels.
    reference_tokens = sum(w * h // 1024 for w, h in sizes)
    if reference_tokens > 20480:
        raise InferenceError("reference_limit", f"These references need {reference_tokens:,} image tokens. "
                             "Ideogram supports 20,480. Use fewer or smaller inputs.")


def available():
    if not PYTHON.is_file() or not (CORE / "comfy_extras/nodes_ideogram4.py").is_file():
        return False
    if runtime() == "mlx":
        # ComfyUI's BF16 image model, autoencoder and Magic Prompt LoRA, with the MLX runtime's own 8-bit Qwen.
        from mlx_runtime import verified
        return verified() and all(weight_ready(p) for p in (
            MODELS / "diffusion_models" / WEIGHTS["bf16_dit"]["name"], MODELS / "vae" / VAE, MODELS / "loras" / MAGIC_PROMPT))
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
    if size in ("auto", "original"):
        width, height = w, h
        if size == "auto" and w * h > LARGE_AREA:
            # The picture's own shape at the largest area. Rounded as the page's editFit rounds it.
            scale = math.sqrt(LARGE_AREA / (w * h))
            width, height = int(w * scale + 0.5), int(h * scale + 0.5)
        if min(width, height) < 256 or max(width, height) > 8192 or width * height > 4096**2 or max(w, h) > 6 * min(w, h):
            raise ValueError(f"Original size {w} × {h} exceeds Ideogram's supported canvas. Choose Standard or Small.")
        return width, height
    area = SMALL_AREA if size == "small" else 768 * 1024
    scale = min(math.sqrt(area / (w * h)), 1536 / max(w, h))
    if size == "source":
        scale = min(1, scale)
    return tuple(max(256, round(edge * scale / 32) * 32) for edge in (w, h))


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


def reference_plan(primary, extras, grid, *, compose=False, expansion=False, upscale_factor=None):
    """The renderer and retry planner must count exactly the same inputs."""
    if upscale_factor:
        size = upscale_reference_size(grid, upscale_factor)
    elif expansion:
        size = canvas_size(*primary.size, "source")
    else:
        size = canvas(primary) if compose else grid
    references = [(primary, size)]
    references.extend((path, canvas(path)) for path in extras)
    return references


def generate(*, prompt, width, height, seed, output_path, on_progress, on_phase, init_image=None,
             reference_images=(), lora=None, selection=None, session=None, compose=False,
             freedom=creative_freedom.DEFAULT, expansion=None, steps=12,
             effort="auto", backend="comfy", upscale_factor=None):
    request = dict(prompt=prompt, reference=init_image, extra_references=reference_images, output=output_path, lora=lora,
                   width=width, height=height, seed=seed, selection=selection, compose=compose,
                   creative_freedom=freedom, expansion=expansion,
                   steps=steps, effort=effort, backend=backend, upscale_factor=upscale_factor,
                   keep_alive=session is not None)
    return (session or InferenceSession()).request(request, on_progress=on_progress, on_phase=on_phase)


def configure():
    """Start ComfyUI for this worker. GPU memory is ComfyUI's to manage: the worker sets none of its memory
    options. It does not run ComfyUI's main.py, so the two steps there that start the dynamic VRAM manager
    are repeated here as main.py has them. Compare them with main.py whenever install.js moves to another
    ComfyUI version."""
    import torch

    sys.path.insert(0, str(CORE))
    from comfy.cli_args import args, enables_dynamic_vram

    if not torch.cuda.is_available() and not torch.backends.mps.is_available():
        args.cpu = True
    args.disable_all_custom_nodes = True

    # main.py, before ComfyUI's modules load.
    import comfy_aimdo.control

    if enables_dynamic_vram():
        headroom = None if args.reserve_vram is None else int(args.reserve_vram * 1024 ** 3)
        comfy_aimdo.control.init(simple_vram_headroom=headroom, nvml_pressure=not args.disable_nvml_pressure)

    import folder_paths
    import nodes
    import comfy.memory_management
    import comfy.model_management as mm
    import comfy.model_patcher

    # main.py, after they load: on a GPU the manager supports, models load through it.
    supported = mm.is_nvidia() or (mm.is_amd() and mm.rocm_version >= (7, 14))
    if args.enable_dynamic_vram or (enables_dynamic_vram() and supported):
        if (args.enable_dynamic_vram or mm.torch_version_numeric >= (2, 8)) and comfy_aimdo.control.init_devices(
                (d.index, int(args.vram_headroom * 1024 ** 3)) for d in mm.get_all_torch_devices()):
            comfy.model_patcher.CoreModelPatcher = comfy.model_patcher.ModelPatcherDynamic
            comfy.memory_management.aimdo_enabled = True
    for kind in ("diffusion_models", "text_encoders", "vae", "loras"):
        folder_paths.add_model_folder_path(kind, str(MODELS / kind), is_default=True)


def load_encoder():
    import comfy.sd

    return comfy.sd.load_clip(ckpt_paths=[str(MODELS / "text_encoders" / weight_names()[1])],
                              clip_type=comfy.sd.CLIPType.IDEOGRAM4)


def render(request, state, phase, progress):
    """One image job on ComfyUI: pipeline.render, which every runtime shares, with ComfyUI's steps."""
    import pipeline

    return pipeline.render(request, ComfySteps(state), phase, progress)


class ComfySteps:
    """One image job's inference on ComfyUI, in the order pipeline.render asks for it."""

    # creative_freedom.single_pass reads ComfyUI's Ideogram module itself.
    ideogram = None

    def __init__(self, state):
        self.state = state

    def check_memory(self, width, height, references):
        """Nothing to check here: ComfyUI offloads models and falls back to tiled VAE passes when memory runs
        short."""

    def picture(self, image):
        import numpy as np
        import torch

        pixels = np.asarray(image, dtype=np.float32)
        return torch.from_numpy(pixels).div_(255.0)[None]

    @contextmanager
    def rendering(self):
        import torch

        with torch.inference_mode():
            self.dit_name, _ = weight_names()
            yield

    def load_encoder(self):
        self.encoder = self.state.pop("encoder", None) or load_encoder()

    def writer(self):
        import nodes

        _, writer = nodes.LoraLoader().load_lora(None, self.encoder, MAGIC_PROMPT, 0, 1)
        return writer

    def writing(self, writer, on_tokens):
        from comfy.text_encoders.token_stream import stream_generated_tokens

        return stream_generated_tokens(on_tokens)

    def magic_prompt(self, writer, prompt, seed, width, height, images):
        from comfy_extras.nodes_ideogram4 import Ideogram46MagicPrompt

        return Ideogram46MagicPrompt.execute(
            clip=writer, prompt=prompt, seed=seed, width=width, height=height, images=images)[0]

    def encode_prompt(self, prompt, references):
        # Ideogram 4.6 drops the template's assistant turn itself when reference latents are attached.
        import nodes

        self.cond = nodes.CLIPTextEncode().encode(self.encoder, prompt)[0]
        self.encoder = None
        self.release()

    def load_vae(self):
        import nodes

        self.vae = nodes.VAELoader().load_vae(VAE)[0]

    def encode_references(self, images, mask=None):
        from comfy_extras.nodes_edit_model import ReferenceLatent, ReferenceMultiLatent

        if mask is not None:
            # ReferenceMultiLatent would return a blank canvas.
            for name, image in images.items():
                reference = {"samples": self.vae.encode(image)}
                self.cond = ReferenceLatent.execute(self.cond, reference)[0]
                if name == "image1":
                    grid = reference["samples"].shape[-2:]
                    self.latent = dict(reference, noise_mask=mask(grid))
        else:
            refs = ReferenceMultiLatent.execute(
                positive=self.cond, resolution={"resolution": "keep resolution"}, vae=self.vae, images=images)
            self.cond, self.latent = refs[0], refs[2]

    def expansion_canvas(self, scene, margins, size):
        import image_actions

        self.latent = image_actions.expansion_latent(scene, margins, size, self.vae)

    def release(self):
        import gc
        import comfy.model_management as mm

        mm.unload_all_models()
        gc.collect()
        mm.soft_empty_cache()

    def blank_canvas(self, width, height):
        from comfy_extras.nodes_flux import EmptyFlux2LatentImage

        self.latent = EmptyFlux2LatentImage.execute(width=width, height=height, batch_size=1)[0]

    def load_image_model(self, steps, width, height, lora, progress):
        import nodes
        import comfy.utils
        import pipeline
        from comfy_extras.nodes_custom_sampler import BasicGuider
        from comfy_extras.nodes_ideogram4 import Ideogram4Scheduler

        self.sigmas = Ideogram4Scheduler.execute(steps=steps, width=width, height=height, **pipeline.SCHEDULE)[0]
        model = nodes.UNETLoader().load_unet(self.dit_name, "default")[0]
        if lora:
            from diffusion_lora import apply_adapter
            model = apply_adapter(model, pipeline.lora_path(lora))
        self.guider = BasicGuider.execute(model, self.cond)[0]
        comfy.utils.set_progress_bar_enabled(False)
        comfy.utils.set_progress_bar_global_hook(progress)

    def sample(self, seed, steps, progress):
        from comfy_extras.nodes_custom_sampler import KSamplerSelect, RandomNoise, SamplerCustomAdvanced

        self.sampled = SamplerCustomAdvanced.execute(
            noise=RandomNoise.execute(noise_seed=seed)[0], guider=self.guider,
            sampler=KSamplerSelect.execute(sampler_name="euler")[0],
            sigmas=self.sigmas, latent_image=self.latent)[0]
        del self.guider
        self.release()

    def decode(self):
        import nodes

        return nodes.VAEDecode().decode(self.vae, self.sampled)[0]

    def snapback(self, decoded, original):
        import pipeline
        from comfy_extras.nodes_ideogram4 import Ideogram46Snapback

        return Ideogram46Snapback.execute(decoded, original, **pipeline.SNAPBACK)[0]

    def to_image(self, decoded):
        import numpy as np
        from PIL import Image

        pixels = (decoded[0].float().clamp(0, 1).cpu().numpy() * 255).round().astype(np.uint8)
        return Image.fromarray(pixels)


class ComfyWorker:
    """The worker loop's hooks on ComfyUI, for pipeline.serve. The chat model stays loaded between turns."""

    def __init__(self):
        self.state = {}
        self.configured = False

    def forget_thinking(self):
        self.state.pop("thinking", None)

    def upscale(self, request, phase, progress):
        import image_actions

        return image_actions.upscale(request, phase, progress)

    def start(self):
        if not self.configured:
            configure()
            self.configured = True

    def job(self):
        return nullcontext()

    def render(self, request, phase, progress):
        return render(request, self.state, phase, progress)

    def between_jobs(self):
        import gc
        import comfy.model_management as mm
        import comfy.utils

        comfy.utils.set_progress_bar_global_hook(None)
        mm.unload_all_models()
        gc.collect()
        mm.soft_empty_cache()

    def chatting(self):
        import torch

        return torch.inference_mode()

    def chat_model(self, phase):
        if "encoder" not in self.state:
            phase("load_encoder")
            self.state["encoder"] = load_encoder()
        return self.state["encoder"]

    def thinking(self):
        import thinking

        if "thinking" not in self.state:
            import comfy.model_management as mm
            mm.unload_all_models()
            mm.soft_empty_cache()
            self.state["thinking"] = thinking.load()
        return self.state["thinking"]

    def explain(self, exc):
        return exc


def infer(output):
    import pipeline

    pipeline.serve(ComfyWorker(), output)


def main():
    # Reserve a private copy of the protocol pipe. Library prints, native stdout
    # writes and tracebacks go to the launcher's diagnostic stream instead.
    with os.fdopen(os.dup(sys.stdout.fileno()), "w", encoding="utf-8") as output:
        os.dup2(sys.stderr.fileno(), sys.stdout.fileno())
        infer(output)


if __name__ == "__main__":
    main()
