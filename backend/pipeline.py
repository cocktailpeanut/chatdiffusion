"""What a ChatDiffusion worker does with a job, on every platform.

The decisions live here once: which pictures an edit reads and at what size, when Ideogram's writer
prepares the prompt and how, what the image model starts from, when Snapback runs and how the result is
finished. Each runtime supplies only the inference behind those decisions: engine46.py runs ComfyUI
(Windows, Linux, Intel Macs, macOS 13) and mac_engine.py runs MLX (Apple Silicon with macOS 14 or newer).

A runtime gives `serve` a worker, with the job loop's hooks, and gives `render` one job's steps:

    worker: forget_thinking() upscale(request, phase, progress) start() job() render(request, phase, progress)
            between_jobs() chatting() chat_model(phase) thinking() explain(exc)
    steps:  picture(image) check_memory(width, height, references) rendering() load_encoder() writer()
            writing(writer, on_tokens) ideogram
            magic_prompt(writer, prompt, seed, width, height, images) encode_prompt(prompt, references)
            load_vae() encode_references(images, mask=None) expansion_canvas(scene, margins, size) release()
            blank_canvas(width, height) load_image_model(steps, width, height, lora, progress)
            sample(seed, steps, progress) decode() snapback(decoded, original) to_image(decoded)
"""
import json
import sys
import traceback

import creative_freedom
from job_errors import failure_code

# Ideogram 4.6's scheduler and Snapback settings.
SCHEDULE = dict(mu=1.25, std=2.25, alpha=0.25)
SNAPBACK = dict(change_threshold=15, blur=8, feather=60, shade_match=True)
# The writer is told which picture is being changed. Measured: without this it rebuilt
# an edit from the second picture and lost what the first one had.
CANVAS_NOTE = "Image 1 is the canvas. Additional references follow in their numbered order.\nCurrent request: "


def lora_path(name):
    import engine46

    path = engine46.available_loras().get(name)
    if path is None:
        raise ValueError("The selected diffusion LoRA is unavailable.")
    return path


def render(request, steps, phase, progress):
    """One image job. Returns the caption the image model read."""
    import engine46
    from PIL import Image, ImageOps

    width, height = request["width"], request["height"]
    step_count = request.get("steps", 12)

    def load_reference(path, size, *, stretch=False):
        if isinstance(path, Image.Image):
            source = path
        else:
            with Image.open(path) as image:
                source = image.convert("RGB")
        if source.size != size:
            source = (source.resize(size, Image.Resampling.LANCZOS) if stretch else
                      ImageOps.pad(source, size, method=Image.Resampling.LANCZOS))
        return steps.picture(source)

    images, references = {}, []
    base_size = (width, height)
    expansion = request.get("expansion")
    selected = request.get("selection") is not None and not expansion
    upscale_factor = request.get("upscale_factor")
    compose = request.get("compose") or bool(upscale_factor)
    if request.get("reference"):
        primary = request["reference"]
        if expansion:
            import image_actions
            scene = primary = image_actions.expansion_source(primary, request.get("selection"))
        elif selected:
            from selection import read_selection, context_box, sampling_mask, composite
            with Image.open(primary) as image:
                bounds, mask = read_selection(request["selection"], image.size)
                scene = image.convert("RGB")
            crop = context_box(bounds, scene.size)
            # Keep the full scene for compositing only. Sending it as another
            # reference can make Magic Prompt recreate the scene inside the crop.
            primary = scene.crop(crop)
            width, height = engine46.canvas_size(*primary.size, "standard")
        width, height = engine46.render_grid(width, height)
        references = engine46.reference_plan(primary, request.get("extra_references", ()), (width, height),
                                             compose=compose, expansion=expansion, upscale_factor=upscale_factor)
        engine46.check_edit_tokens([size for _, size in references])
        # The picture being changed is its own canvas at another size, so it fills the canvas. Padding it
        # would put black bars in the result. Pictures that are only references keep their shape.
        for i, (path, size) in enumerate(references, 1):
            stretch = i == 1 and (bool(upscale_factor) or not compose)
            images[f"image{i}"] = load_reference(path, size, stretch=stretch)

    # Before any model loads: a runtime that cannot fall back to smaller passes refuses what will not fit.
    steps.check_memory(width, height, [size for _, size in references])
    with steps.rendering():
        phase("load_encoder")
        steps.load_encoder()
        prompt = request["prompt"]
        if not engine46.has_caption(prompt, bool(images)):
            if len(images) > 1 and not compose:
                prompt = CANVAS_NOTE + prompt
            prompt = write_instruction(steps, request, prompt, images, width, height, phase, progress)
        phase("encode_instruction")
        steps.encode_prompt(prompt, references=bool(images))
        phase("load_vae")
        steps.load_vae()
        if images:
            phase("encode_reference")
            if selected:
                # The encoded crop is both a reference and the sampler's unpainted context.
                steps.encode_references(images, mask=lambda grid: sampling_mask(crop, bounds, mask, grid))
            else:
                # The canvas is blank, sized from the first reference.
                steps.encode_references(images)
            if expansion:
                steps.expansion_canvas(scene, expansion, (width, height))
            steps.release()
        if not images or compose:
            steps.blank_canvas(width, height)
        phase("load_diffusion")
        steps.load_image_model(step_count, width, height, request.get("lora"), progress)
        phase("sampling")
        progress(0, step_count)
        steps.sample(request["seed"], step_count, progress)
        phase("decode")
        decoded = steps.decode()
        if images:
            phase("finish_image")
        if images and not (selected or compose or expansion):
            original = (images["image1"] if base_size == (width, height) else
                        load_reference(request["reference"], base_size, stretch=True))
            decoded = steps.snapback(decoded, original)
        result = steps.to_image(decoded)
        if selected:
            result = composite(scene, result, crop, bounds, mask)
        elif expansion:
            result = image_actions.finish_expansion(scene, result, expansion)
        elif images and result.size != base_size:
            result = result.resize(base_size, Image.Resampling.LANCZOS)
        phase("save")
        result.save(request["output"])
        return json.loads(prompt)


def write_instruction(steps, request, prompt, images, width, height, phase, progress):
    """Ideogram's writer prepares every prompt. With pictures it writes edit instructions.
    From text alone, Low runs its caption pass and High runs both passes. Its own function, so no
    reference to the writer outlives the writing."""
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

    phase("load_adapter")
    writer = steps.writer()
    phase("prepare_instruction")
    with steps.writing(writer, token_progress):
        if not images and request.get("creative_freedom", creative_freedom.DEFAULT) == "low":
            prompt = creative_freedom.single_pass(writer, prompt, width, height, request["seed"], ig=steps.ideogram)
        else:
            prompt = steps.magic_prompt(writer, prompt, request["seed"], width, height, images)
    del writer
    steps.release()
    return prompt


def talk(request, worker, phase, progress, text):
    """A chat turn: conversation.py decides what to do with the message and answers it."""
    from conversation import decoder, respond

    def deliberate(*args, **kwargs):
        writer = decoder(worker.thinking(), request["seed"], deliberate=True,
                         heartbeat=lambda count: progress(count, 0))
        return writer(*args, **kwargs)

    with worker.chatting():
        return respond(worker.chat_model(phase), request, phase, text,
                       writer=deliberate if request.get("effort") == "thinking" else None)


def serve(worker, output):
    """The worker loop: one JSON request per line on stdin, JSON events on output."""
    def send(*event):
        print(json.dumps(event), file=output, flush=True)

    def phase(key):
        send("phase", key)

    def progress(step, total, *unused, **kwargs):
        send("progress", int(step), int(total))

    try:
        for line in sys.stdin:
            request = json.loads(line)
            if request.get("operation") != "talk" or request.get("effort") != "thinking":
                worker.forget_thinking()
            if request.get("operation") == "upscale":
                send("result", worker.upscale(request, phase, progress))
                break
            worker.start()
            if request.get("operation") != "talk":
                with worker.job():
                    result = worker.render(request, phase, progress)
                if not request.get("keep_alive"):
                    send("result", result)
                    break
                worker.between_jobs()
                send("result", result)
                continue
            with worker.job():
                result = talk(request, worker, phase, progress, lambda text: send("text", text))
            send("result", result)
    except Exception as exc:
        exc = worker.explain(exc)
        send("error", failure_code(exc), str(exc) or type(exc).__name__)
        traceback.print_exc()
