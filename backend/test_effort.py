"""Offline tests for the optional model and image effort settings."""
import hashlib
import io
import tempfile
import threading
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

import effort
import engine46
import mlx_image
import pipeline
import mlx_runtime
import optional_models as models
import thinking
import verify_mlx


class Response(io.BytesIO):
    status = 200
    headers = {}


class DownloadTests(unittest.TestCase):
    def setUp(self):
        self.folder = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.spec = models.Artifact("weights", 5, hashlib.sha256(b"model").hexdigest())
        self.path = self.folder / self.spec.name
        self.manager = models.ModelManager(self.folder, (self.spec,))
        self.fetch = self.enterContext(patch.object(models, "urlopen"))

    def wait(self, expected):
        deadline = time.monotonic() + 5
        while (info := self.manager.status())["state"] == "downloading" and time.monotonic() < deadline:
            time.sleep(.01)
        self.assertEqual(info["state"], expected, info)
        return info

    def test_explicit_install_verify_restart_and_remove(self):
        self.wait("missing")
        self.fetch.assert_not_called()
        with self.assertRaises(ValueError):
            self.manager.acquire()
        self.fetch.return_value = Response(b"model")
        self.manager.change("download")
        self.wait("ready")
        self.assertEqual(self.path.read_bytes(), b"model")
        self.manager = models.ModelManager(self.folder, (self.spec,))
        self.wait("ready")
        self.fetch.assert_called_once()
        self.manager.acquire()
        with self.assertRaises(ValueError):
            self.manager.change("remove")
        self.manager.release()
        other = self.folder / "other"
        other.touch()
        self.assertEqual(self.manager.change("remove")["state"], "missing")
        self.assertTrue(other.exists())
        self.assertFalse(self.path.exists())

    def test_pause_and_resume_without_duplicate_transfers(self):
        reading, resume = threading.Event(), threading.Event()

        class SlowResponse(Response):
            def read(self, size):
                reading.set()
                resume.wait(3)
                return super().read(size)

        self.fetch.return_value = SlowResponse(b"mo")
        self.manager.change("download")
        self.assertTrue(reading.wait(3))
        self.manager.change("download")
        self.manager.change("pause")
        resume.set()
        self.assertEqual(self.wait("paused")["received"], 2)
        self.fetch.assert_called_once()
        rest = Response(b"del")
        rest.status, rest.headers = 206, {"Content-Range": "bytes 2-4/5"}
        self.fetch.return_value = rest
        self.manager.change("download")
        self.wait("ready")
        self.assertEqual(self.fetch.call_args.args[0].get_header("Range"), "bytes=2-")
        self.assertEqual(self.path.read_bytes(), b"model")

    def test_bad_or_replaced_file_never_becomes_ready(self):
        self.fetch.return_value = Response(b"xxxxx")
        self.manager.change("download")
        self.wait("error")
        self.assertFalse(self.path.exists())
        self.fetch.return_value = Response(b"model")
        self.manager.change("download")
        self.wait("ready")
        self.path.unlink()
        self.path.write_bytes(b"broken")
        with self.assertRaises(ValueError):
            self.manager.acquire()
        self.wait("error")

    def test_network_interruption_and_ignored_range(self):
        self.fetch.return_value = Response(b"mo")
        self.manager.change("download")
        self.assertEqual(self.wait("error")["received"], 2)
        self.fetch.return_value = Response(b"model")
        self.manager.change("download")
        self.wait("ready")
        self.assertEqual(self.path.read_bytes(), b"model")


class EffortTests(unittest.TestCase):
    def test_only_apple_silicon_downloads_the_thinking_configuration(self):
        # The MLX worker reads it; ComfyUI brings its own Qwen3-VL configuration.
        extra = (models.MAC_CONFIG,) if models.supported() else ()
        self.assertEqual(models.thinking.files, models.THINKING + extra)
        self.assertTrue(all(spec.name.endswith(".safetensors") for spec in models.THINKING))

    def test_mlx_runs_on_apple_silicon_with_macos_14_after_a_successful_check(self):
        env = Path(self.enterContext(tempfile.TemporaryDirectory()))
        python = env / "bin/python"
        receipt = env / ".chatdiffusion-verified"
        packages = env / "lib/python3.12/site-packages"
        transformer = packages / "mflux/models/ideogram4_6/model/ideogram4_6_transformer/transformer.py"
        node = env / "ComfyUI/comfy_extras/nodes_ideogram4.py"
        for file in (python, transformer, packages / "mlx/core.test.so", packages / "mlx_vlm/models/qwen3_vl/__init__.py", node):
            file.parent.mkdir(parents=True, exist_ok=True)
            file.touch()
        self.enterContext(patch.multiple(mlx_runtime, MLX_PYTHON=python, VERIFIED=receipt))
        files = self.enterContext(patch.object(mlx_runtime, "models_ready", return_value=True))
        self.enterContext(patch.object(verify_mlx, "VERIFIED", receipt))
        self.enterContext(patch.object(verify_mlx, "check_models"))
        check = self.enterContext(patch.object(verify_mlx, "check_sampling"))
        self.enterContext(patch.multiple(engine46, PYTHON=python, CORE=env / "ComfyUI"))
        weights = self.enterContext(patch.object(engine46, "weight_ready", return_value=True))
        machine = self.enterContext(patch.object(mlx_runtime.platform, "machine", return_value="arm64"))
        self.enterContext(patch.multiple(mlx_runtime.sys, platform="darwin", prefix=str(env)))
        darwin = self.enterContext(patch.object(mlx_runtime.os, "uname", return_value=SimpleNamespace(release="23.0.0")))
        self.assertEqual(engine46.runtime(), "mlx")
        self.assertFalse(engine46.mlx_available())
        verify_mlx.main()
        self.assertTrue(engine46.mlx_available() and engine46.available())
        # The BF16 image model, the autoencoder and the Magic Prompt LoRA come from ComfyUI's folder.
        self.assertEqual({path.name for (path,), _ in weights.call_args_list},
                         {engine46.WEIGHTS[key]["name"] for key in ("bf16_dit", "vae", "magic_prompt")})
        weights.return_value = False
        self.assertFalse(engine46.mlx_available())
        weights.return_value = True
        files.return_value = False
        self.assertFalse(engine46.mlx_available())
        files.return_value = True
        receipt.write_text("outdated dependencies")
        self.assertFalse(engine46.mlx_available())
        verify_mlx.main()
        check.side_effect = RuntimeError("Metal failed")
        with self.assertRaisesRegex(RuntimeError, "Metal failed"):
            verify_mlx.main()
        self.assertFalse(engine46.mlx_available())
        # macOS 13, Intel Macs and other systems keep the ComfyUI runtime. Only macOS is asked for its version.
        darwin.return_value = SimpleNamespace(release="22.6.0")
        self.assertEqual(engine46.runtime(), "comfy")
        darwin.return_value = SimpleNamespace(release="23.0.0")
        machine.return_value = "x86_64"
        self.assertEqual(engine46.runtime(), "comfy")
        darwin.side_effect = AttributeError("os.uname is not available")
        for system in ("win32", "linux"):
            with patch.object(mlx_runtime.sys, "platform", system):
                self.assertEqual(engine46.runtime(), "comfy")

    def test_step_policy(self):
        self.assertEqual([effort.steps(level) for level in effort.LEVELS], [6, 12, 12])
        for args in (dict(lora="a"), dict(selection={}), dict(expansion=True)):
            self.assertEqual(effort.steps("fast", **args), 12)

    def test_incomplete_reasoning_is_not_an_answer(self):
        self.assertEqual(thinking.answer_ids([1, 2]), [])
        self.assertEqual(thinking.answer_ids([1, thinking.END_THINK]), [])
        self.assertEqual(thinking.answer_ids([1, 2, thinking.END_THINK, 3]), [3])

    def test_apple_sampler_geometry_and_projections(self):
        ref = np.arange(128*2*4).reshape(1, 128, 2, 4)
        np.testing.assert_array_equal(mlx_image.from_tokens(mlx_image.to_tokens(ref), 2, 4), ref)
        # A token holds one 2×2 cell of the 32-channel latent, channels fastest.
        self.assertEqual(mlx_image.to_tokens(ref)[0, 0, :3].tolist(), [0, 32, 64])
        refs, positions = mlx_image.reference_tokens([ref, ref], 3)
        self.assertEqual(refs.shape, (1, 4, 512))
        self.assertEqual(positions.tolist(), [[3, 3, 3], [3, 3, 4], [6, 6, 6], [6, 6, 7]])
        self.assertEqual(mlx_image.reference_tokens([], 3)[0].shape, (1, 0, 512))
        self.assertEqual(mlx_image.grid_positions(2, 4, 65536)[[0, 7]].tolist(), [[65536]*3, [65536, 65537, 65539]])
        values = np.arange(6)
        adapted = dict(mlx_image.transformer_weights({"model.diffusion_model.layers.0.attention.qkv.weight": values,
                                                      "layers.0.attention.o.weight": values}))
        self.assertEqual(adapted["layers.0.attention.to_k.weight"].tolist(), [2, 3])
        # ComfyUI's ideogram4_sigmas for the same requests.
        np.testing.assert_array_equal(mlx_image.sigmas(6, 512, 512, **pipeline.SCHEDULE), np.float32(
            [0.9998766183853149, 0.9685285687446594, 0.9019548296928406, 0.7772998809814453,
             0.5697579383850098, 0.2835949957370758, 0.0]))
        np.testing.assert_array_equal(mlx_image.sigmas(4, 1536, 1024, **pipeline.SCHEDULE), np.float32(
            [0.9998766183853149, 0.9614149928092957, 0.8452655076980591, 0.5449627041816711, 0.0]))
        # Noise for a seed is torch's on every platform.
        self.assertEqual(mlx_image.noise((2,), 0).tolist(), [np.float32(1.5409960746765137), np.float32(-0.293428897857666)])
        # A brush mask reaches the latent grid by bilinear resampling.
        np.testing.assert_allclose(mlx_image.mask_to_grid(np.kron(np.eye(2), np.ones((4, 4)))[None], 2, 2), np.eye(2))
        # LoRA layers are named the way ComfyUI's loader mounts the checkpoint, with or without a prefix.
        for key in ("layers.0.attention.o.weight", "model.diffusion_model.layers.0.attention.o.weight"):
            self.assertEqual(mlx_image.comfy_names([key]), {"diffusion_model.layers.0.attention.o.weight": key})
        self.assertIs(adapted["layers.0.attention.to_out.0.weight"], values)
