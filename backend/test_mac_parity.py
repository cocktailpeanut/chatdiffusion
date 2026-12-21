"""The Apple Silicon worker against the ComfyUI code it mirrors.

ComfyUI's own functions run here. The parts that need MLX run in the MLX environment, when it is installed,
and send their results back for the comparison."""

import ast
import inspect
import json
import subprocess
import sys
import tempfile
import textwrap
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from PIL import Image

import engine46
import mlx_image
import pipeline
import mlx_runtime
import mlx_text

# Behind the app's own modules: ComfyUI has a server.py too.
if str(engine46.CORE) not in sys.path:
    sys.path.append(str(engine46.CORE))

# (temperature, top_k, top_p) as conversation.py, creative_freedom.py and Magic Prompt call them.
SAMPLING = ((0.65, 20, 0.85), (0.7, 20, 0.8), (1.0, 50, 0.95), (0.7, 0, 0.8), (0.7, 20, 1.0))
PICTURES = ((37, 53), (480, 640), (725, 1024), (3500, 4000))

# Runs in the MLX environment: mlx-vlm's processor on comfy_pixels' output, and the MLX token filter.
MLX_SIDE = """
import json, sys
import numpy as np
import torch
sys.path.insert(0, sys.argv[1])
import mlx.core as mx
import mlx_image
import mlx_text
from types import SimpleNamespace
from mlx_text import Qwen
from mlx_vlm.generate.dispatch import _prepare_generation_inputs

work = sys.argv[2]
# The chat Qwen's own processor and mlx-vlm's input step, as Qwen.tokenize and Qwen.generate use them.
folder = mlx_text.folder("chat")
config = SimpleNamespace(**json.loads((folder / "config.json").read_text()))
model = SimpleNamespace(config=config)
processor = mlx_text.qwen_processor(folder)
pictures = [torch.from_numpy(np.load(f"{{work}}/picture{{i}}.npy")) for i in range({pictures})]
for i, picture in enumerate(pictures):
    tokens = Qwen.tokenize(None, "Describe it.", images=[picture])
    ids, pixels, _, extra = _prepare_generation_inputs(model, processor, tokens["prompt"], tokens["images"], None, None, {{}})
    np.save(f"{{work}}/patches{{i}}.npy", np.array(pixels))
    np.save(f"{{work}}/grid{{i}}.npy", np.array(extra["image_grid_thw"]))
    np.save(f"{{work}}/pads{{i}}.npy", np.array((np.array(ids) == config.image_token_id).sum()))
tokens = Qwen.tokenize(None, "Compare.", images=pictures[:2])
_, pixels, _, extra = _prepare_generation_inputs(model, processor, tokens["prompt"], tokens["images"], None, None, {{}})
np.save(f"{{work}}/pair.npy", np.array(pixels))
logits = mx.array(np.load(f"{{work}}/logits.npy"))
for i, settings in enumerate(json.loads(sys.argv[3])):
    kept, indices = mlx_text.comfy_sampler(*settings).filtered(logits)
    probs = mx.softmax(kept, axis=-1)
    full = np.zeros(logits.shape, np.float32)
    rows = np.arange(logits.shape[0])[:, None]
    full[rows, np.arange(logits.shape[1]) if indices is None else np.array(indices)] = np.array(probs)
    np.save(f"{{work}}/probs{{i}}.npy", full)
start, source, mask = (np.load(f"{{work}}/{{name}}.npy") for name in ("start", "source", "mask"))
_, _, h, w = start.shape
for name, keep in (("plain", None), ("masked", 1.0 - mx.array(mask).reshape(1, h * w, 1))):
    out = mlx_image.euler(lambda x, sigma: mx.tanh(0.7 * x + 0.3 * sigma), mx.array(mlx_image.to_tokens(start)),
                          mx.array(mlx_image.to_tokens(source)), np.load(f"{{work}}/schedule.npy"), keep)
    np.save(f"{{work}}/{{name}}.npy", np.array(mlx_image.from_tokens(out, h, w)))
"""


def statements(func, skip_imports=False):
    """A function's arguments and statements, without its docstring and, if asked, its imports."""
    node = ast.parse(textwrap.dedent(inspect.getsource(func))).body[0]
    body = [s for s in node.body if not (isinstance(s, ast.Expr) and isinstance(s.value, ast.Constant))]
    if skip_imports:
        body = [s for s in body if not isinstance(s, (ast.Import, ast.ImportFrom))]
    return ast.dump(node.args), [ast.dump(s) for s in body]


class ComfyCode(unittest.TestCase):
    def test_copied_functions_are_comfyuis(self):
        from comfy.text_encoders import qwen_vl
        from comfy_extras import nodes_ideogram4

        self.assertEqual(statements(mlx_image.comfy_snapback, skip_imports=True), statements(nodes_ideogram4.snapback))
        self.assertEqual(statements(mlx_text.smart_resize), statements(qwen_vl.smart_resize))

    def test_magic_prompt_makes_the_calls_the_comfyui_node_makes(self):
        from comfy_extras import nodes_ideogram4

        import creative_freedom

        rng = np.random.default_rng(5)
        pictures = [Image.fromarray(rng.integers(0, 256, (h, w, 3), dtype=np.uint8)) for h, w in ((768, 1366), (1500, 1100))]
        edit = {"instruction_caption": {"style_that_stay_the_same": "s", "target_canvas": "t",
                "content_change_instructions": [{"desc": "d", "type": "obj", "bbox": [1]}], "high_level_instruction": "h"}}
        brief, caption = {"prompt": "a brief"}, {"aspect_ratio": "4:3", "high_level_description": "house",
                "compositional_deconstruction": {"elements": [{"desc": "door", "bbox": [1], "x": 1, "type": "obj"}]}}

        class Writer:
            # Answers in turn and records every call, with each picture as the Mac's Qwen reads it.
            def __init__(self, answers):
                self.answers, self.calls = [json.dumps(a) for a in answers], []

            def tokenize(self, text, images=(), **kwargs):
                self.calls.append(("tokenize", text, kwargs, [mlx_text.comfy_pixels(im) for im in images]))
                return len(self.calls)

            def generate(self, tokens, **kwargs):
                self.calls.append(("generate", tokens, kwargs))
                return [len(self.calls)]

            def decode(self, ids):
                return "Here: " + self.answers.pop(0) + " done"

        def compare(answers, comfy, mac):
            windows, apple = Writer(answers), Writer(answers)
            expected, mine = comfy(windows), mac(apple)
            self.assertEqual(mine, expected)
            self.assertEqual(len(apple.calls), len(windows.calls))
            for theirs, ours in zip(windows.calls, apple.calls):
                self.assertEqual(ours[:3], theirs[:3])
                if ours[0] == "tokenize":
                    self.assertEqual(len(ours[3]), len(theirs[3]))
                    for a, b in zip(ours[3], theirs[3]):
                        np.testing.assert_array_equal(a, b)

        node = nodes_ideogram4.Ideogram46MagicPrompt.execute
        ig = mlx_text.Ideogram(Path(nodes_ideogram4.__file__))
        tensors = {f"image{i}": torch.from_numpy(np.asarray(p, np.float32)).div_(255.0)[None] for i, p in enumerate(pictures, 1)}
        # engine46 calls the node with its reference tensors; mac_engine calls magic_prompt with the same pictures.
        compare([edit], lambda w: node(clip=w, prompt="Make it red", seed=9, width=1366, height=768, images=tensors)[0],
                lambda w: mlx_text.magic_prompt(w, ig, "Make it red", 9, 1366, 768, pictures))
        compare([brief, caption], lambda w: node(clip=w, prompt="A house", seed=9, width=1024, height=768, images={})[0],
                lambda w: mlx_text.magic_prompt(w, ig, "A house", 9, 1024, 768, []))
        compare([caption], lambda w: creative_freedom.single_pass(w, "A house", 1024, 768, 9),
                lambda w: creative_freedom.single_pass(w, "A house", 1024, 768, 9, ig=ig))
        for name in ("magic_prompt_aspect_ratio", "extract_first_json_object"):
            self.assertEqual(statements(getattr(mlx_text.Ideogram, name)), statements(getattr(nodes_ideogram4, name)))
        self.assertEqual(ig.MAGIC_PROMPT_EDIT, nodes_ideogram4.MAGIC_PROMPT_EDIT)
        self.assertEqual((ig.MAGIC_PROMPT_T2I_BRIEF, ig.MAGIC_PROMPT_T2I_CAPTION),
                         (nodes_ideogram4.MAGIC_PROMPT_T2I_BRIEF, nodes_ideogram4.MAGIC_PROMPT_T2I_CAPTION))
        self.assertEqual((mlx_text.ELEMENT_KEYS, mlx_text.INSTRUCTION_KEYS),
                         (nodes_ideogram4.ELEMENT_KEYS, nodes_ideogram4.INSTRUCTION_KEYS))

    def test_schedule_noise_and_mask_come_from_comfyuis_code(self):
        import comfy.utils
        from comfy_extras.nodes_custom_sampler import Noise_RandomNoise
        from comfy_extras.nodes_ideogram4 import Ideogram4Scheduler

        for steps, width, height in ((4, 1024, 768), (8, 1088, 768), (50, 512, 1536)):
            expected = Ideogram4Scheduler.execute(steps=steps, width=width, height=height, **pipeline.SCHEDULE)[0]
            np.testing.assert_array_equal(mlx_image.sigmas(steps, width, height, **pipeline.SCHEDULE), expected.numpy())
        for seed, shape in ((0, (1, 128, 48, 64)), (2 ** 40 + 3, (1, 128, 30, 44))):
            expected = Noise_RandomNoise(seed).generate_noise({"samples": torch.zeros(shape)})
            np.testing.assert_array_equal(mlx_image.noise(shape, seed), expected.numpy())
        mask = np.random.default_rng(1).random((770, 1090), dtype=np.float32)
        expected = comfy.utils.reshape_mask(torch.from_numpy(mask)[None], (1, 128, 48, 68))
        np.testing.assert_array_equal(mlx_image.mask_to_grid(mask, 48, 68), expected[0, 0].numpy())

    def test_windows_text_model_keeps_comfyuis_token_stream(self):
        # conversation.decoder uses the model's own token stream only when it has one. ComfyUI's has none.
        import comfy.sd

        self.assertFalse(hasattr(comfy.sd.CLIP, "stream_generated_tokens"))

    def test_snapback_and_saved_pixels_match_the_comfyui_node(self):
        from comfy_extras.nodes_ideogram4 import Ideogram46Snapback

        rng = np.random.default_rng(7)
        # On the reference size, and on its floor-32 grid, which ComfyUI first resizes back with bicubic.
        for (h, w), (gh, gw) in (((256, 320), (256, 320)), ((270, 333), (256, 320))):
            with self.subTest(size=(h, w), grid=(gh, gw)):
                original = Image.fromarray(rng.integers(0, 256, (h, w, 3), dtype=np.uint8))
                reference = mlx_image.pixels(original)
                decoded = np.array(Image.fromarray((reference * 255).astype(np.uint8)).resize((gw, gh)), np.float32) / 255
                decoded += rng.normal(0, 0.01, decoded.shape).astype(np.float32)
                decoded[60:160, 80:200] = rng.random((100, 120, 3), dtype=np.float32)
                decoded = np.clip(decoded, 0, 1)
                comfy = Ideogram46Snapback.execute(torch.from_numpy(decoded)[None], torch.from_numpy(reference)[None],
                                                   **pipeline.SNAPBACK)[0]
                expected = (comfy[0].float().clamp(0, 1).cpu().numpy() * 255).round().astype(np.uint8)
                mine = np.asarray(mlx_image.to_image(mlx_image.snapback(decoded, reference, **pipeline.SNAPBACK)))
                self.assertEqual(mine.shape, (h, w, 3))
                np.testing.assert_array_equal(mine, expected)

    def test_qwen_picture_resize_matches_comfyui(self):
        from comfy.text_encoders.qwen_vl import process_qwen2vl_images, qwen2vl_patchify

        rng = np.random.default_rng(3)
        for h, w in PICTURES:
            with self.subTest(size=(h, w)):
                image = torch.from_numpy(rng.integers(0, 256, (h, w, 3)).astype(np.float32)).div_(255.0)[None]
                expected, grid = process_qwen2vl_images(image, patch_size=16, image_mean=[0.5] * 3, image_std=[0.5] * 3)
                resized = torch.from_numpy(mlx_text.comfy_pixels(image))
                mine, mine_grid = qwen2vl_patchify(((resized - 0.5) / 0.5)[None].repeat(2, 1, 1, 1), 16, 2, 2)
                self.assertTrue(torch.equal(grid, mine_grid))
                self.assertTrue(torch.equal(mine, expected))


@unittest.skipUnless(mlx_runtime.MLX_PYTHON.is_file() and (mlx_text.folder("chat") / "config.json").is_file(),
                     "requires the Apple Silicon MLX environment and its chat model")
class MLXSide(unittest.TestCase):
    """mlx-vlm's picture input and the MLX token filter, computed in the MLX environment."""

    @classmethod
    def setUpClass(cls):
        cls.work = Path(tempfile.mkdtemp())
        rng = np.random.default_rng(11)
        cls.pictures = []
        for i, (h, w) in enumerate(PICTURES):
            picture = torch.from_numpy(rng.integers(0, 256, (h, w, 3)).astype(np.float32)).div_(255.0)[None]
            np.save(cls.work / f"picture{i}.npy", picture.numpy())
            cls.pictures.append(picture)
        # Peaked rows like a language model's, and a flat row with ties at the cut-offs.
        cls.logits = np.concatenate([rng.normal(0, 3, (6, 4096)), np.round(rng.normal(0, 1, (2, 4096)), 1)]).astype(np.float32)
        np.save(cls.work / "logits.npy", cls.logits)
        cls.start = mlx_image.noise((1, 128, 6, 10), 77)
        cls.source = rng.normal(0, 1, cls.start.shape).astype(np.float32)
        cls.mask = rng.random((6, 10), dtype=np.float32).round(1)
        cls.schedule = mlx_image.sigmas(6, 1024, 768, **pipeline.SCHEDULE)
        for name in ("start", "source", "mask", "schedule"):
            np.save(cls.work / f"{name}.npy", getattr(cls, name))
        subprocess.run([str(mlx_runtime.MLX_PYTHON), "-c", MLX_SIDE.format(pictures=len(PICTURES)),
                        str(Path(__file__).parent), str(cls.work), json.dumps(SAMPLING)], check=True)

    def test_mlx_vlm_reads_the_pictures_comfyui_reads(self):
        from comfy.text_encoders.qwen_vl import process_qwen2vl_images

        expected = []
        for i, picture in enumerate(self.pictures):
            patches, grid = process_qwen2vl_images(picture, patch_size=16, image_mean=[0.5] * 3, image_std=[0.5] * 3)
            expected.append(patches)
            np.testing.assert_allclose(np.load(self.work / f"patches{i}.npy"), patches.numpy(), rtol=0, atol=1e-6)
            np.testing.assert_array_equal(np.load(self.work / f"grid{i}.npy"), grid.numpy())
            # One <|image_pad|> per merged 2 × 2 patch group, as in ComfyUI's prompt.
            self.assertEqual(int(np.load(self.work / f"pads{i}.npy")), int(grid.prod()) // 4)
        np.testing.assert_allclose(np.load(self.work / "pair.npy"), torch.cat(expected[:2]).numpy(), rtol=0, atol=1e-6)

    def test_mlx_tokens_come_from_comfyuis_distribution(self):
        from comfy.text_encoders.llama import BaseGenerate

        for i, settings in enumerate(SAMPLING):
            with self.subTest(settings=settings):
                logits = torch.from_numpy(self.logits.copy())
                probs, indices = BaseGenerate.processed_probs(None, logits, *settings, 0.0)
                expected = torch.zeros_like(logits)
                expected.scatter_(1, indices, probs) if indices is not None else expected.copy_(probs)
                mine, expected = np.load(self.work / f"probs{i}.npy"), expected.numpy()
                # Token by token on the model-like rows. On the rows with ties at the cut-offs, torch keeps
                # whichever tied token its kernel meets first (CPU and CUDA differ), so compare the probabilities.
                np.testing.assert_allclose(mine[:6], expected[:6], rtol=0, atol=2e-6)
                np.testing.assert_allclose(np.sort(mine[6:]), np.sort(expected[6:]), rtol=0, atol=2e-6)

    def test_mlx_euler_is_comfyuis_sampler(self):
        import comfy.model_base
        import comfy.model_sampling
        import comfy.sampler_helpers
        from comfy.k_diffusion.sampling import sample_euler
        from comfy.samplers import KSAMPLER

        class Sampling(comfy.model_sampling.ModelSamplingDiscreteFlow, comfy.model_sampling.CONST):
            pass

        # Ideogram 4 and 4.6's sampling settings (comfy/supported_models.py).
        inner = SimpleNamespace(model_sampling=Sampling(SimpleNamespace(sampling_settings={"multiplier": 1.0, "shift": 1.0})))
        inner.scale_latent_inpaint = lambda **kw: comfy.model_base.BaseModel.scale_latent_inpaint(inner, **kw)

        class Model:
            # The same stand-in for the image model on both sides: the denoised latent for (x, sigma).
            inner_model, model_patcher, cfg = inner, SimpleNamespace(model=object()), 1.0

            def __call__(self, x, sigma, model_options={}, seed=None):
                return torch.tanh(0.7 * x + 0.3 * sigma.reshape(-1, 1, 1, 1))

        noise, source = torch.from_numpy(self.start), torch.from_numpy(self.source)
        mask = comfy.sampler_helpers.prepare_mask(torch.from_numpy(self.mask)[None], noise.shape, "cpu")
        for name, denoise_mask in (("plain", None), ("masked", mask)):
            with self.subTest(name):
                expected = KSAMPLER(sample_euler).sample(Model(), torch.from_numpy(self.schedule), {}, None, noise,
                                                         source, denoise_mask, disable_pbar=True)
                np.testing.assert_allclose(np.load(self.work / f"{name}.npy"), expected.numpy(), rtol=0, atol=2e-5)
