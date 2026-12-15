"""Offline tests for the optional model and image effort settings."""
import hashlib
import io
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np

import effort
import engine46
import mlx_sampler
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
    def test_mlx_is_only_available_after_a_successful_check_with_current_dependencies(self):
        env = Path(self.enterContext(tempfile.TemporaryDirectory()))
        python = env / "bin/python"
        receipt = env / ".chatdiffusion-verified"
        packages = env / "lib/python3.12/site-packages"
        transformer = packages / "mflux/models/ideogram4_6/transformer.py"
        for file in (python, transformer, packages / "mlx/core.test.so"):
            file.parent.mkdir(parents=True, exist_ok=True)
            file.touch()
        self.enterContext(patch.multiple(mlx_sampler, MLX_PYTHON=python, VERIFIED=receipt))
        self.enterContext(patch.object(verify_mlx, "VERIFIED", receipt))
        check = self.enterContext(patch.object(verify_mlx, "verify"))
        self.enterContext(patch.object(engine46.platform, "machine", return_value="arm64"))
        self.enterContext(patch.multiple(engine46.sys, platform="darwin", prefix=str(env)))
        self.enterContext(patch.object(engine46, "weight_names", return_value=(engine46.WEIGHTS["bf16_dit"]["name"], "")))
        ready = self.enterContext(patch.object(engine46, "available", return_value=True))
        self.assertFalse(engine46.mlx_available())
        verify_mlx.main()
        self.assertTrue(engine46.mlx_available())
        ready.return_value = False
        self.assertFalse(engine46.mlx_available())
        ready.return_value = True
        receipt.write_text("outdated dependencies")
        self.assertFalse(engine46.mlx_available())
        verify_mlx.main()
        check.side_effect = RuntimeError("Metal failed")
        with self.assertRaisesRegex(RuntimeError, "Metal failed"):
            verify_mlx.main()
        self.assertFalse(engine46.mlx_available())

    def test_step_policy(self):
        self.assertEqual([effort.steps(level) for level in effort.LEVELS], [6, 12, 12])
        for args in (dict(lora="a"), dict(selection={}), dict(style=1), dict(expansion=True)):
            self.assertEqual(effort.steps("fast", **args), 12)

    def test_incomplete_reasoning_is_not_an_answer(self):
        self.assertEqual(thinking.answer_ids([1, 2]), [])
        self.assertEqual(thinking.answer_ids([1, thinking.END_THINK]), [])
        self.assertEqual(thinking.answer_ids([1, 2, thinking.END_THINK, 3]), [3])

    def test_deterministic_cache_is_bounded_and_resolution_sensitive(self):
        write = Mock(side_effect=["one", "two", "three", "four"])
        state = {}
        def get(prompt, w):
            return engine46.planned_caption(state, prompt, w, 512, write)
        self.assertEqual(get("a", 512), get("a", 512))
        self.assertEqual(get("a", 768), "two")
        self.assertEqual(get("b", 768), "three")
        self.assertEqual(get("a", 512), "four")

    def test_apple_sampler_geometry_and_projections(self):
        text = np.zeros((1, 3, 8), np.float32)
        ref = np.arange(128*2*4).reshape(1, 128, 2, 4)
        packed = mlx_sampler.pack_inputs(text, [ref, ref], ref, 65536)
        np.testing.assert_array_equal(mlx_sampler.unpack_output(packed["noise"], 2, 4), ref)
        self.assertEqual(packed["refs"].shape, (1, 4, 512))
        self.assertEqual(packed["positions"][0, [3, 5, 7, 14]].tolist(),
                         [[3, 3, 3], [6, 6, 6], [65536]*3, [65536, 65537, 65539]])
        self.assertEqual(mlx_sampler.pack_inputs(text, [], ref, 65536)["refs"].shape, (1, 0, 512))
        values = np.arange(6)
        adapted = dict(mlx_sampler.transformer_weights({"layers.0.attention.qkv.weight": values,
                                                        "layers.0.attention.o.weight": values}))
        self.assertEqual(adapted["layers.0.attention.to_k.weight"].tolist(), [2, 3])
        self.assertIs(adapted["layers.0.attention.to_out.0.weight"], values)
