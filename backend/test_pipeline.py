"""Every platform runs the one job flow in pipeline.py; each runtime supplies only its inference steps."""

import ast
import contextlib
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from PIL import Image

import engine46
import mac_engine
import pipeline


def used_names(variable):
    """The attributes pipeline.py reads from one of its parameters, such as steps or worker."""
    tree = ast.parse(Path(pipeline.__file__).read_text(encoding="utf-8"))
    return {node.attr for node in ast.walk(tree)
            if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) and node.value.id == variable}


class Steps:
    """Records which steps the flow asks a runtime for, with the arguments that carry its decisions."""

    ideogram = SimpleNamespace(magic_prompt_aspect_ratio=lambda w, h: f"{w}:{h}", MAGIC_PROMPT_T2I_CAPTION="",
                               extract_first_json_object=json.loads)

    def __init__(self):
        self.calls = []

    def __getattr__(self, name):
        if name.startswith("_"):
            raise AttributeError(name)

        def step(*args, **kwargs):
            self.calls.append(name)
            return getattr(self, "_" + name, lambda *a, **k: None)(*args, **kwargs)
        return step

    def _picture(self, image):
        return image

    def _rendering(self):
        return contextlib.nullcontext()

    def _writer(self):
        writer = SimpleNamespace(tokenize=lambda text, **kw: text, generate=lambda tokens, **kw: [1],
                                 decode=lambda ids: '{"high_level_description": "a caption"}')
        return writer

    def _writing(self, writer, on_tokens):
        return contextlib.nullcontext()

    def _magic_prompt(self, writer, prompt, seed, width, height, images):
        self.calls[-1] = ("magic_prompt", prompt, len(images))
        key = "instruction_caption" if images else "high_level_description"
        return json.dumps({key: {"edit": prompt} if images else prompt})

    def _encode_prompt(self, prompt, references):
        self.calls[-1] = ("encode_prompt", references)

    def _encode_references(self, images, mask=None):
        self.calls[-1] = ("encode_references", len(images), "mask" if mask else "blank canvas")

    def _check_memory(self, width, height, references):
        self.checked = width, height, len(references)

    def _load_image_model(self, steps, width, height, lora, progress):
        self.size = width, height

    def _to_image(self, decoded):
        return Image.new("RGB", self.size)


class SharedFlowTests(unittest.TestCase):
    def test_both_runtimes_supply_every_step_the_flow_uses(self):
        steps, worker = used_names("steps"), used_names("worker")
        self.assertIn("encode_references", steps)
        self.assertIn("chat_model", worker)
        for runtime in (engine46.ComfySteps({}), mac_engine.MLXSteps(None)):
            self.assertEqual([name for name in sorted(steps) if not hasattr(runtime, name)], [], type(runtime).__name__)
        for runtime in (engine46.ComfyWorker(), mac_engine.MLXWorker()):
            self.assertEqual([name for name in sorted(worker) if not hasattr(runtime, name)], [], type(runtime).__name__)

    def test_both_workers_render_and_serve_through_the_flow(self):
        with patch.object(pipeline, "render", lambda request, steps, phase, progress: type(steps)), \
                patch.object(pipeline, "serve", lambda worker, output: type(worker)):
            self.assertIs(engine46.ComfyWorker().render({}, None, None), engine46.ComfySteps)
            worker = mac_engine.MLXWorker()
            worker.models = object()
            self.assertIs(worker.render({}, None, None), mac_engine.MLXSteps)
            self.assertIsNone(engine46.infer(None))
            self.assertIsNone(mac_engine.infer(None))
        with patch.object(pipeline, "serve") as serve:
            engine46.infer("out")
            mac_engine.infer("out")
        self.assertEqual([type(call.args[0]) for call in serve.call_args_list], [engine46.ComfyWorker, mac_engine.MLXWorker])

    def test_what_each_job_asks_of_the_runtime(self):
        root = tempfile.TemporaryDirectory()
        self.addCleanup(root.cleanup)
        photo, second = Path(root.name, "photo.png"), Path(root.name, "second.png")
        Image.new("RGB", (640, 480), "gray").save(photo)
        Image.new("RGB", (300, 500), "white").save(second)
        caption = json.dumps({"high_level_description": "a bicycle"})
        rectangle = {"x": 100, "y": 80, "width": 200, "height": 150}
        margins = {"left": 64, "top": 0, "right": 96, "bottom": 32}
        start = ["picture", "check_memory", "rendering", "load_encoder"]
        writing = ["writer", "writing", "release"]
        finish = ["load_image_model", "sample", "decode"]
        jobs = {
            "text, low freedom": (dict(prompt="a bicycle", width=1024, height=768),
                                  ["check_memory", "rendering", "load_encoder", *writing, ("encode_prompt", False), "load_vae",
                                   "blank_canvas", *finish, "to_image"]),
            "text, high freedom": (dict(prompt="a bicycle", width=1024, height=768, creative_freedom="high"),
                                   ["check_memory", "rendering", "load_encoder", "writer", "writing", ("magic_prompt", "a bicycle", 0),
                                    "release", ("encode_prompt", False), "load_vae", "blank_canvas", *finish, "to_image"]),
            "text, structured caption": (dict(prompt=caption, width=1024, height=768),
                                         ["check_memory", "rendering", "load_encoder", ("encode_prompt", False), "load_vae",
                                          "blank_canvas", *finish, "to_image"]),
            "edit": (dict(prompt="make it night", width=640, height=480, reference=str(photo)),
                     [*start, "writer", "writing", ("magic_prompt", "make it night", 1), "release",
                      ("encode_prompt", True), "load_vae", ("encode_references", 1, "blank canvas"), "release",
                      *finish, "snapback", "to_image"]),
            "edit, two pictures": (dict(prompt="add it", width=640, height=480, reference=str(photo),
                                        extra_references=[str(second)]),
                                   ["picture", "picture", "check_memory", "rendering", "load_encoder", "writer", "writing",
                                    ("magic_prompt", pipeline.CANVAS_NOTE + "add it", 2), "release",
                                    ("encode_prompt", True), "load_vae", ("encode_references", 2, "blank canvas"),
                                    "release", *finish, "snapback", "to_image"]),
            "compose": (dict(prompt="a collage", width=1024, height=1024, reference=str(photo),
                             extra_references=[str(second)], compose=True),
                        ["picture", "picture", "check_memory", "rendering", "load_encoder", "writer", "writing",
                         ("magic_prompt", "a collage", 2), "release", ("encode_prompt", True), "load_vae",
                         ("encode_references", 2, "blank canvas"), "release", "blank_canvas", *finish, "to_image"]),
            "selection": (dict(prompt="add a hat", width=640, height=480, reference=str(photo), selection=rectangle),
                          [*start, "writer", "writing", ("magic_prompt", "add a hat", 1), "release",
                           ("encode_prompt", True), "load_vae", ("encode_references", 1, "mask"), "release",
                           *finish, "to_image"]),
            "expansion": (dict(prompt="extend it", width=800, height=512, reference=str(photo), expansion=margins),
                          [*start, "writer", "writing", ("magic_prompt", "extend it", 1), "release",
                           ("encode_prompt", True), "load_vae", ("encode_references", 1, "blank canvas"),
                           "expansion_canvas", "release", *finish, "to_image"]),
            "creative upscale": (dict(prompt="Upscale", width=1280, height=960, reference=str(photo), upscale_factor=2),
                                 [*start, "writer", "writing", ("magic_prompt", "Upscale", 1), "release",
                                  ("encode_prompt", True), "load_vae", ("encode_references", 1, "blank canvas"),
                                  "release", "blank_canvas", *finish, "to_image"]),
        }
        for name, (request, expected) in jobs.items():
            with self.subTest(name):
                steps = Steps()
                events = []
                pipeline.render(dict(request, seed=1, output=str(Path(root.name, "out.png"))), steps,
                                lambda key: events.append(key), lambda *args: None)
                self.assertEqual(steps.calls, expected)
                self.assertEqual(events[-1], "save")
                # The memory check sees the size that is sampled, and every reference.
                pictures = sum(call == "picture" for call in steps.calls)
                self.assertEqual(steps.checked, (*steps.size, pictures))

    def test_the_picture_being_edited_fills_its_canvas(self):
        """An edit's canvas is the picture itself at another size. Padding it would put black bars in the result."""
        root = tempfile.TemporaryDirectory()
        self.addCleanup(root.cleanup)
        photo, output = Path(root.name, "upscaled.png"), Path(root.name, "out.png")
        Image.new("RGB", (2688, 1536), "white").save(photo)
        for edit_size, canvas in (("auto", (2032, 1161)), ("standard", (1184, 672)), ("original", (2688, 1536))):
            with self.subTest(edit_size):
                self.assertEqual(engine46.canvas(photo, edit_size), canvas)
                steps, seen = Steps(), []
                steps._picture = lambda image: image
                steps._snapback = lambda decoded, original: seen.append(original)
                steps._encode_references = lambda images, mask=None: seen.append(images["image1"])
                pipeline.render(dict(prompt="make it night", width=canvas[0], height=canvas[1], reference=str(photo),
                                     seed=1, output=str(output)), steps, lambda key: None, lambda *args: None)
                # The model reads the picture on the 32-pixel grid. Snapback compares the result with the
                # picture at the canvas size, and the result is saved at that size.
                self.assertEqual(steps.size, engine46.render_grid(*canvas))
                self.assertEqual([image.size for image in seen], [steps.size, canvas])
                for image in seen:
                    self.assertEqual(image.getextrema(), ((255, 255),) * 3)
                with Image.open(output) as result:
                    self.assertEqual(result.size, canvas)


if __name__ == "__main__":
    unittest.main()
