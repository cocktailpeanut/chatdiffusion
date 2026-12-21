"""The Apple Silicon worker: chat, prompt writing and rendering on MLX in one process.

pipeline.py decides what every job does, on every platform; this file supplies MLX's inference for it,
as engine46.py supplies ComfyUI's. Qwen3-VL and Ideogram's Magic Prompt writer share the 8-bit MLX Qwen
in mlx_models.json; the writer adds Ideogram's Magic Prompt LoRA from ComfyUI's model folder while it
writes, as ComfyUI does. The image model and its autoencoder come from ComfyUI's model files. Models
stay loaded between turns while memory allows.
"""
import gc
import os
import subprocess
import sys
import time
from contextlib import contextmanager, nullcontext

import engine46
from job_errors import InferenceError
from verify_weights import WEIGHTS

GIB = 1024 ** 3
# Kept free beside the loaded models for activations. A 1536 px edit with references peaked at about 5 GiB.
HEADROOM = 7 * GIB
# MLX keeps freed buffers for reuse. Without a cap, the VAE's float32 passes left 18 GB of them behind.
# mflux's low-RAM mode uses the same 1 GB.
CACHE_LIMIT = 1000 ** 3
# Dropped first when memory runs short. The chat model goes last: every turn starts with it.
EVICTION_ORDER = ("writer", "thinking", "image", "chat")
# Working memory of the steps that grow with the picture, measured with MLX 0.32 and mflux 0.25 on
# 2026-12-20, plus MARGIN. The strip encoder needs 1.9 GiB per megapixel of a reference, the strip decoder
# 2.4 per megapixel made. A sampling step grows with the square of its tokens: for the image model's head
# size (256), MLX picks its unfused attention on Macs before the M5, so the scores for every pair of tokens
# exist at once. It needed 2.0 GiB at 5,100 tokens, 5.9 at 10,900 (a 1920 x 1056 edit), 12.6 at 17,400 and
# 18.5 at 21,500. MLX's fused attention kernel never holds them all, so its memory grows only with the
# tokens, but its steps are slower (14% at 1440 x 1440 on an M1 Max). It needed 1.4 GiB at 5,100 tokens,
# 2.3 at 10,900, 3.8 at 21,500 and 5.9 at 33,400: 0.51 GiB and 169 kB a token.
MARGIN = 1.1
ENCODE_PER_PIXEL, DECODE_PER_PIXEL = 1.9 * GIB / 1e6, 2.4 * GIB / 1e6
SAMPLE_PER_TOKEN, SAMPLE_PER_TOKEN_PAIR = 237_000, 31.8
SAMPLE_FUSED, SAMPLE_FUSED_PER_TOKEN = 0.51 * GIB, 169_000
# macOS's memory pressure levels, as Activity Monitor's Memory Pressure graph shows them. A 64 GB M1 Max reached
# warning with 45% of its memory free and nothing swapped out yet: about where the worker's half of the memory
# stops fitting beside other apps, so a model loaded then makes macOS move them to disk.
PRESSURE_NORMAL, PRESSURE_WARNING = 1, 2
# How long macOS gets to recover after ChatDiffusion unloads its own models, in half-second checks. After 27 GB
# was freed at warning, that Mac reported normal again in 2.5 s.
PRESSURE_CHECKS = 10
# The caption's length before the writer has written it, for the check before any model loads. Sampling
# checks again with the caption it was given.
TEXT_TOKENS = 1024


def working_memory(width, height, references=(), text=TEXT_TOKENS):
    """The bytes each step that grows with the picture needs beside its models: encoding the largest picture
    (a reference, or the frame of an expansion), one sampling step with MLX's default attention or with its
    fused kernel, and decoding. The image model reads the caption's tokens, one per 16 x 16 pixels of the
    canvas and one per 32 x 32 pixels of each reference."""
    tokens = text + width * height // 256 + sum(w * h // 1024 for w, h in references)
    largest = max([w * h for w, h in references] + ([width * height] if references else [0]))
    return {"encode": MARGIN * ENCODE_PER_PIXEL * largest,
            "sample": MARGIN * (SAMPLE_PER_TOKEN * tokens + SAMPLE_PER_TOKEN_PAIR * tokens ** 2),
            "sample_fused": MARGIN * (SAMPLE_FUSED + SAMPLE_FUSED_PER_TOKEN * tokens),
            "decode": MARGIN * DECODE_PER_PIXEL * width * height}


def memory_pressure():
    """macOS's memory pressure level now: 1 normal, 2 warning, 4 critical. Normal if macOS does not say."""
    try:
        out = subprocess.run(["sysctl", "-n", "kern.memorystatus_vm_pressure_level"],
                             capture_output=True, text=True, timeout=5).stdout
        return int(out)
    except (OSError, ValueError, subprocess.SubprocessError):
        return PRESSURE_NORMAL


def size_of(*paths):
    return sum(p.stat().st_size for path in paths for p in ([path] if path.is_file() else path.glob("*.safetensors")))


class Models:
    """Load each model on first use and keep it while it fits the budget beside the next step's model."""

    def __init__(self):
        import mlx.core as mx
        from mlx_text import folder

        # Half the Mac's memory, so macOS and other apps keep the rest. On a 64 GB Mac the chat model and
        # the BF16 image model take turns, as ComfyUI's models did (about 26 GB at peak).
        self.budget = mx.device_info()["memory_size"] // 2
        mx.set_cache_limit(CACHE_LIMIT)
        self.loaded = {}
        self.dit = engine46.MODELS / "diffusion_models" / WEIGHTS["bf16_dit"]["name"]
        self.sizes = {"chat": size_of(folder("chat")), "writer": size_of(engine46.MODELS / "loras" / engine46.MAGIC_PROMPT),
                      "vae": 2 * size_of(engine46.MODELS / "vae" / engine46.VAE)}
        # BF16 is faster per step than 8-bit on Apple GPUs and is the reference precision.
        # 8-bit (8.5 bits per weight with its scales) when BF16 would not fit the budget on its own.
        bf16 = size_of(self.dit)
        self.bits = None if bf16 + self.sizes["vae"] + HEADROOM <= self.budget else 8
        self.sizes["image"] = bf16 if self.bits is None else bf16 * 17 // 32

    def has(self, key):
        return key in self.loaded

    def need(self, width, height, references=()):
        """The most memory a job's pictures need at any step, beside the models that step cannot do without:
        the VAE to encode and decode, the image model and the VAE to sample."""
        work = working_memory(width, height, references)
        vae, image = self.sizes["vae"], self.sizes["image"]
        return CACHE_LIMIT + max(vae + work["encode"], image + vae + work[self.sampling(work)], vae + work["decode"])

    def fits(self, keep, size):
        """Whether a step's working memory fits in the budget beside the models in keep alone."""
        return sum(self.sizes[key] for key in keep) + size + CACHE_LIMIT <= self.budget

    def sampling(self, work):
        """Which sampling step of working_memory a job uses: MLX's default attention, the fastest, when it
        fits beside the image model and the VAE; otherwise the fused kernel, which needs far less."""
        return "sample" if self.fits(("image", "vae"), work["sample"]) else "sample_fused"

    def reserve(self, size, keep):
        """Unload models other than keep until a step's working memory fits in the budget beside the rest.
        False if it does not fit even then."""
        def fits():
            return sum(self.sizes.get(k, 0) for k in self.loaded) + size + CACHE_LIMIT <= self.budget

        for other in EVICTION_ORDER:
            if fits():
                return True
            if other not in keep:
                self.drop(other)
        return fits()

    @contextmanager
    def working(self):
        """Return the buffers a request freed to the system when it ends. Nothing is wired, so macOS
        can still page the models out when other apps need the memory."""
        import mlx.core as mx

        try:
            yield
        finally:
            mx.synchronize()
            mx.clear_cache()

    def drop(self, key):
        import mlx.core as mx

        if self.loaded.pop(key, None) is not None:
            if key == "chat":
                self.loaded.pop("encoder", None)
            gc.collect()
            mx.clear_cache()

    def _get(self, key, load, size, keep=()):
        if key not in self.loaded:
            for other in EVICTION_ORDER:
                if sum(self.sizes.get(k, 0) for k in self.loaded) + size + HEADROOM <= self.budget:
                    break
                if other != key and other not in keep:
                    self.drop(other)
            if size:
                self.relieve_pressure(key, keep, size)
            self.loaded[key] = load()
        return self.loaded[key]

    def relieve_pressure(self, key, keep, size):
        """Before a model loads: if macOS reports memory pressure, unload the models this step can do without
        and give macOS a moment. Pressure that stays comes from other apps, and loading would make the Mac
        swap them out, so the job stops instead."""
        if memory_pressure() < PRESSURE_WARNING:
            return
        for other in EVICTION_ORDER:
            if other != key and other not in keep:
                self.drop(other)
        for _ in range(PRESSURE_CHECKS):
            time.sleep(0.5)
            if memory_pressure() < PRESSURE_WARNING:
                return
        raise InferenceError("memory_pressure", (
            "macOS reports that this Mac is low on memory, even with ChatDiffusion's other models unloaded. "
            f"The next step loads about {size / GIB:.0f} GB more, which would make macOS move other apps to disk. "
            "Quit apps you are not using, such as virtual machines or Docker, then retry."))

    def chat(self):
        from mlx_text import Qwen, folder

        return self._get("chat", lambda: Qwen(folder("chat")), self.sizes["chat"])

    def encoder(self):
        """The image model's prompt encoder. It is the chat model's text layers, so it adds nothing to the
        chat model's size and must never unload it: the encoder would keep those weights alive unplanned."""
        from mlx_image import PromptEncoder

        qwen = self.chat()
        return self._get("encoder", lambda: PromptEncoder(qwen), 0, keep=("chat",))

    def writer(self):
        """The chat Qwen and the Magic Prompt LoRA's layers, which qwen.adapter adds while it writes."""
        from mlx_text import Ideogram, read_adapter

        qwen = self.chat()

        def load():
            return (read_adapter(engine46.MODELS / "loras" / engine46.MAGIC_PROMPT),
                    Ideogram(engine46.CORE / "comfy_extras" / "nodes_ideogram4.py"))
        layers, ideogram = self._get("writer", load, self.sizes["writer"], keep=("chat",))
        return qwen, layers, ideogram

    def thinking(self):
        import optional_models
        from mlx_text import Qwen, folder

        size = size_of(optional_models.DIRECTORY)
        self.sizes["thinking"] = size
        return self._get("thinking", lambda: Qwen(optional_models.DIRECTORY, processor=folder("chat")),
                         size, keep=("chat",))

    def vae(self):
        from mlx_image import Autoencoder

        return self._get("vae", lambda: Autoencoder(engine46.MODELS / "vae" / engine46.VAE), self.sizes["vae"])

    def image(self, adapter=None):
        """The image model, with the diffusion LoRA file at adapter applied, or none."""
        from mlx_image import ImageModel

        current = self.loaded.get("image")
        if current is not None:
            current.use_adapter(adapter)
            return current
        return self._get("image", lambda: ImageModel(self.dit, bits=self.bits, adapter=adapter),
                         self.sizes["image"], keep=("vae",))


class MLXSteps:
    """One image job's inference on MLX, in the order pipeline.render asks for it. Models stay loaded in
    Models between steps and jobs, so release() has nothing to free. Nothing here keeps the chat model:
    when the image model's load drops it from Models, its memory must return to the system."""

    budget = None

    def __init__(self, models):
        self.models = models
        self.ideogram = self.layers = None
        self.references, self.canvas, self.mask = [], None, None
        self.job = 0, 0, ()

    def picture(self, image):
        return image

    def check_memory(self, width, height, references):
        """Refuse a job whose pictures would not fit in the budget even with every other model unloaded and
        the fused attention kernel, before any model loads. MLX cannot fall back to smaller passes when memory
        runs out, as ComfyUI does."""
        self.job = width, height, references
        need = self.models.need(width, height, references)
        if need > self.models.budget:
            raise self.too_large(need)

    def too_large(self, need):
        return InferenceError("memory_budget", (
            f"This picture needs about {need / GIB:.0f} GB of memory, more than ChatDiffusion uses on this Mac "
            f"({self.models.budget / GIB:.0f} GB, half of its memory). "
            + ("Choose Standard or use smaller inputs." if self.job[2] else "Choose a smaller size.")))

    def make_room(self, step, keep, text=TEXT_TOKENS):
        """Unload the models a step does not use if its working memory needs their room."""
        size = working_memory(*self.job, text=text)[step]
        if not self.models.reserve(size, keep):
            raise self.too_large(sum(self.models.sizes[key] for key in keep) + size + CACHE_LIMIT)

    def rendering(self):
        return nullcontext()

    def load_encoder(self):
        self.models.chat()

    def writer(self):
        qwen, self.layers, self.ideogram = self.models.writer()
        return qwen

    @contextmanager
    def writing(self, writer, on_tokens):
        # The writer is the chat Qwen with Ideogram's Magic Prompt LoRA added while it writes.
        with writer.adapter(self.layers), writer.stream_generated_tokens(on_tokens):
            yield

    def magic_prompt(self, writer, prompt, seed, width, height, images):
        from mlx_text import magic_prompt

        return magic_prompt(writer, self.ideogram, prompt, seed, width, height, list(images.values()))

    def encode_prompt(self, prompt, references):
        self.cond = self.models.encoder()(prompt, references=references)

    def load_vae(self):
        self.vae = self.models.vae()

    def encode_references(self, images, mask=None):
        self.make_room("encode", keep=("vae",))
        self.references = [self.vae.encode(image) for image in images.values()]
        if mask is not None:
            self.canvas = self.references[0]
            _, _, h, w = self.canvas.shape
            self.mask = mask((h, w)).numpy()
        else:
            self.canvas, self.mask = self.vae.empty(*images["image1"].size), None

    def expansion_canvas(self, scene, margins, size):
        import image_actions

        frame, self.mask = image_actions.expansion_canvas(scene, margins, size)
        self.make_room("encode", keep=("vae",))
        self.canvas = self.vae.encode(frame)

    def release(self):
        pass

    def blank_canvas(self, width, height):
        self.canvas, self.mask = self.vae.empty(width, height), None

    def load_image_model(self, steps, width, height, lora, progress):
        import mlx_image
        import pipeline

        self.schedule = mlx_image.sigmas(steps, width, height, **pipeline.SCHEDULE)
        self.model = self.models.image(pipeline.lora_path(lora) if lora else None)

    def sample(self, seed, steps, progress):
        import mlx_image

        mask = None
        if self.mask is not None:
            _, _, h, w = self.canvas.shape
            mask = mlx_image.mask_to_grid(self.mask, h, w)
        # The caption is written now: its length decides the rest, including the attention.
        text = self.cond.shape[1]
        step = self.models.sampling(working_memory(*self.job, text=text))
        self.make_room(step, keep=("image", "vae"), text=text)
        self.sampled = self.model.sample(self.cond, self.references, self.canvas, seed, self.schedule,
                                         mask=mask, progress=progress, fused_attention=step == "sample_fused")
        self.model = self.references = self.cond = None

    def decode(self):
        # The image model is done: it goes too if the decoder needs its room.
        self.make_room("decode", keep=("vae",))
        return self.vae.decode(self.sampled)

    def snapback(self, decoded, original):
        import mlx_image
        import pipeline

        return mlx_image.snapback(decoded, mlx_image.pixels(original), **pipeline.SNAPBACK)

    def to_image(self, decoded):
        import mlx_image

        return mlx_image.to_image(decoded)


class MLXWorker:
    """The worker loop's hooks on MLX, for pipeline.serve."""

    def __init__(self):
        self.models = None

    def forget_thinking(self):
        if self.models is not None:
            self.models.drop("thinking")

    def upscale(self, request, phase, progress):
        raise ValueError("Natural upscaling runs in the standard runtime.")

    def start(self):
        if self.models is None:
            self.models = Models()

    def job(self):
        return self.models.working()

    def render(self, request, phase, progress):
        import pipeline

        return pipeline.render(request, MLXSteps(self.models), phase, progress)

    def between_jobs(self):
        pass

    def chatting(self):
        return nullcontext()

    def chat_model(self, phase):
        if not self.models.has("chat"):
            phase("load_encoder")
        return self.models.chat()

    def thinking(self):
        return self.models.thinking()

    def explain(self, exc):
        if out_of_memory(exc):
            return InferenceError("out_of_memory", "The Mac ran out of memory for this job. "
                                  "Close other apps or choose a smaller size.")
        return exc


def out_of_memory(exc):
    text = str(exc)
    return isinstance(exc, RuntimeError) and ("Insufficient Memory" in text or "OutOfMemory" in text
                                              or "metal::malloc" in text)


def infer(output):
    import pipeline

    pipeline.serve(MLXWorker(), output)


def main():
    # Reserve a private copy of the protocol pipe. Library prints, native stdout
    # writes and tracebacks go to the launcher's diagnostic stream instead.
    with os.fdopen(os.dup(sys.stdout.fileno()), "w", encoding="utf-8") as output:
        os.dup2(sys.stderr.fileno(), sys.stdout.fileno())
        infer(output)


if __name__ == "__main__":
    main()
