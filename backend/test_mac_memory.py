"""mac_engine.Models: which models stay loaded on a Mac whose memory budget is short."""

import sys
import types
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import mac_engine

GIB = 1024 ** 3
MEMORY_PRESSURE = mac_engine.memory_pressure


class Model:
    """A stand-in for a loaded model. The prompt encoder records the chat model it reads; the image model
    records the attention it samples with."""

    def __init__(self, *args, **kwargs):
        self.args = args

    def use_adapter(self, adapter):
        pass

    def sample(self, *args, fused_attention, **kwargs):
        self.fused_attention = fused_attention
        return "latent"


class MemoryPlanTests(unittest.TestCase):
    def setUp(self):
        mlx = types.ModuleType("mlx")
        mlx.core = types.SimpleNamespace(clear_cache=lambda: None)
        stand_ins = {"mlx_text.Qwen": Model, "mlx_text.folder": lambda name: name,
                     "mlx_text.read_adapter": Model, "mlx_text.Ideogram": Model,
                     "mlx_image.PromptEncoder": Model, "mlx_image.Autoencoder": Model, "mlx_image.ImageModel": Model}
        for target, value in stand_ins.items():
            self.enterContext(patch(target, value))
        self.enterContext(patch.dict(sys.modules, {"mlx": mlx, "mlx.core": mlx.core}))
        # macOS reports normal memory pressure unless a test says otherwise, and its waits take no time.
        self.enterContext(patch.object(mac_engine, "memory_pressure", return_value=mac_engine.PRESSURE_NORMAL))
        self.enterContext(patch.object(mac_engine.time, "sleep"))

    def models(self, memory_gib, image_gib):
        """Models as Models.__init__ plans them, with the shipped models' sizes."""
        models = object.__new__(mac_engine.Models)
        models.budget, models.loaded, models.dit, models.bits = memory_gib * GIB // 2, {}, None, None
        models.sizes = {"chat": 9.2 * GIB, "writer": 0.8 * GIB, "vae": 0.6 * GIB, "image": image_gib * GIB}
        return models

    def turns(self, models):
        """The model calls of an edit, a chat question and a new picture, in pipeline.render's order."""
        def check(_):
            # The encoder holds the chat model's weights: it must never be loaded without them.
            if "encoder" in models.loaded:
                self.assertIn("chat", models.loaded)
                self.assertIs(models.loaded["encoder"].args[0], models.loaded["chat"])
            return sorted(models.loaded)

        calls = []
        for render in (True, False, True):
            calls.append(check(models.chat()))
            if render:
                calls.append(check(models.writer()))
                calls.append(check(models.encoder()))
                calls.append(check(models.vae()))
                calls.append(check(models.image()))
        return calls

    def test_prompt_encoder_keeps_the_chat_model_it_reads(self):
        # 32 GB, 8-bit image model: the chat model and the Magic Prompt LoRA already pass the budget with
        # its headroom. The writer makes way for the encoder; the chat model goes when the VAE loads.
        self.assertEqual(self.turns(self.models(32, 9.2)), [
            ["chat"], ["chat", "writer"], ["chat", "encoder"], ["vae"], ["image", "vae"],
            ["chat", "vae"],
            ["chat", "vae"], ["chat", "vae", "writer"], ["chat", "encoder", "vae"], ["chat", "encoder", "vae"],
            ["image", "vae"]])

    def test_larger_macs_keep_the_chat_model_until_the_image_model_loads(self):
        # 64 GB, BF16 image model: the chat model and the image model take turns.
        self.assertEqual(self.turns(self.models(64, 17.3)), [
            ["chat"], ["chat", "writer"], ["chat", "encoder", "writer"], ["chat", "encoder", "vae", "writer"],
            ["image", "vae"],
            ["chat", "vae"],
            ["chat", "vae"], ["chat", "vae", "writer"], ["chat", "encoder", "vae", "writer"],
            ["chat", "encoder", "vae", "writer"], ["image", "vae"]])

    def test_jobs_that_cannot_fit_are_refused_before_any_model_loads(self):
        cases = {  # (memory GiB, image model GiB): [(width, height, references, fits)]
            (32, 9.2): [(1024, 1024, [], True), (1088, 768, [(1088, 768)], True), (1344, 1344, [], True),
                        (1920, 1056, [(1920, 1056)], True), (2048, 2048, [], True),
                        (2880, 2880, [], False), (4032, 3024, [(4032, 3024)], False)],
            (64, 17.3): [(1920, 1056, [(1920, 1056)], True), (1920, 1440, [(1920, 1440)], True),
                         (2048, 2048, [(2048, 2048)], True), (4032, 3024, [(4032, 3024)], False)]}
        for (memory, image), jobs in cases.items():
            for width, height, references, fits in jobs:
                with self.subTest(memory=memory, size=(width, height), references=len(references)):
                    models = self.models(memory, image)
                    steps = mac_engine.MLXSteps(models)
                    if fits:
                        steps.check_memory(width, height, references)
                        continue
                    with self.assertRaises(mac_engine.InferenceError) as raised:
                        steps.check_memory(width, height, references)
                    self.assertEqual(raised.exception.code, "memory_budget")
                    self.assertIn(f"({memory // 2} GB, half of its memory)", str(raised.exception))
                    self.assertTrue(str(raised.exception).endswith(
                        "Choose Standard or use smaller inputs." if references else "Choose a smaller size."))
                    self.assertEqual(models.loaded, {})

    def test_a_step_unloads_what_it_does_not_use_until_its_working_memory_fits(self):
        models = self.models(32, 9.2)
        # As a larger budget leaves them after writing: the chat model, its encoder, the writer and the VAE.
        models.loaded = {key: Model() for key in ("chat", "encoder", "writer", "vae")}
        models.reserve(5 * GIB, keep=("vae",))
        self.assertEqual(sorted(models.loaded), ["chat", "encoder", "vae"])
        models.reserve(8 * GIB, keep=("vae",))
        self.assertEqual(sorted(models.loaded), ["vae"])
        models.image()
        models.reserve(5 * GIB, keep=("image", "vae"))
        self.assertEqual(sorted(models.loaded), ["image", "vae"])
        # The decoder may need the image model's room once sampling is done.
        self.assertTrue(models.reserve(7 * GIB, keep=("vae",)))
        self.assertEqual(sorted(models.loaded), ["vae"])

    def sampled_with_fused_attention(self, models, width, height, references, text=mac_engine.TEXT_TOKENS):
        """Whether MLXSteps.sample asks the image model for the fused kernel, with a caption of text tokens."""
        steps = mac_engine.MLXSteps(models)
        steps.check_memory(width, height, references)
        models.vae()
        steps.model, steps.cond, steps.schedule = models.image(), SimpleNamespace(shape=(1, text)), None
        model = steps.model
        steps.sample(seed=0, steps=20, progress=None)
        return model.fused_attention

    def test_sampling_uses_the_fused_kernel_only_when_the_default_attention_does_not_fit(self):
        cases = {  # (memory GiB, image model GiB): [(width, height, references, fused)]
            (32, 9.2): [(1024, 1024, [], False), (1088, 768, [(1088, 768)], False), (1344, 1344, [], False),
                        (1920, 1056, [(1920, 1056)], True), (2048, 2048, [], True)],
            (64, 17.3): [(1024, 1024, [], False), (1920, 1056, [(1920, 1056)], False),
                         (1920, 1440, [(1920, 1440)], False), (2048, 2048, [(2048, 2048)], True)]}
        for (memory, image), jobs in cases.items():
            for width, height, references, fused in jobs:
                with self.subTest(memory=memory, size=(width, height), references=len(references)):
                    self.assertIs(self.sampled_with_fused_attention(
                        self.models(memory, image), width, height, references), fused)

    def test_a_caption_too_long_for_the_default_attention_samples_with_the_fused_kernel(self):
        # A 1344 x 1344 picture on a 32 GB Mac: the default attention fits a 1,024-token caption, not one
        # of 3,000. The fused kernel fits that one; a caption longer than any Magic Prompt does not fit at all.
        self.assertIs(self.sampled_with_fused_attention(self.models(32, 9.2), 1344, 1344, []), False)
        self.assertIs(self.sampled_with_fused_attention(self.models(32, 9.2), 1344, 1344, [], text=3000), True)
        models = self.models(32, 9.2)
        with self.assertRaises(mac_engine.InferenceError) as raised:
            self.sampled_with_fused_attention(models, 1344, 1344, [], text=40_000)
        self.assertEqual(raised.exception.code, "memory_budget")
        self.assertEqual(sorted(models.loaded), ["image", "vae"])

    def test_pressure_from_its_own_models_is_relieved_by_unloading_them(self):
        models = self.models(64, 17.3)
        models.chat(), models.writer()

        def pressure():
            return mac_engine.PRESSURE_WARNING if {"chat", "writer"} & set(models.loaded) else mac_engine.PRESSURE_NORMAL

        with patch.object(mac_engine, "memory_pressure", pressure):
            models.vae()
        self.assertEqual(sorted(models.loaded), ["vae"])

    def test_pressure_from_other_apps_stops_the_job_before_the_model_loads(self):
        models = self.models(64, 17.3)
        models.chat(), models.writer(), models.vae()
        with patch.object(mac_engine, "memory_pressure", return_value=mac_engine.PRESSURE_WARNING), \
                self.assertRaises(mac_engine.InferenceError) as raised:
            models.image()
        self.assertEqual(raised.exception.code, "memory_pressure")
        self.assertIn("about 17 GB more", str(raised.exception))
        self.assertTrue(str(raised.exception).endswith("Quit apps you are not using, such as virtual machines or Docker, then retry."))
        # Everything the step could do without is gone, and the image model never loaded.
        self.assertEqual(sorted(models.loaded), ["vae"])

    def test_the_prompt_encoder_adds_no_memory_so_pressure_does_not_stop_it(self):
        models = self.models(64, 17.3)
        models.chat()
        with patch.object(mac_engine, "memory_pressure", return_value=mac_engine.PRESSURE_WARNING):
            models.encoder()
        self.assertEqual(sorted(models.loaded), ["chat", "encoder"])

    def test_pressure_reads_normal_when_macos_does_not_say(self):
        self.enterContext(patch.object(mac_engine, "memory_pressure", MEMORY_PRESSURE))
        with patch.object(mac_engine.subprocess, "run", side_effect=FileNotFoundError):
            self.assertEqual(mac_engine.memory_pressure(), mac_engine.PRESSURE_NORMAL)
        with patch.object(mac_engine.subprocess, "run", return_value=SimpleNamespace(stdout="")):
            self.assertEqual(mac_engine.memory_pressure(), mac_engine.PRESSURE_NORMAL)
        with patch.object(mac_engine.subprocess, "run", return_value=SimpleNamespace(stdout="2\n")):
            self.assertEqual(mac_engine.memory_pressure(), mac_engine.PRESSURE_WARNING)


if __name__ == "__main__":
    unittest.main()
