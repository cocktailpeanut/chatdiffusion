"""Exercise the install repair path against isolated files, never installed weights."""

import hashlib
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import engine46
import verify_weights as checks


class WeightChecks(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.models = Path(temp.name)
        self.specs = {
            "upscale": dict(folder="upscale", name="up.pth", sha256=hashlib.sha256(b"valid").hexdigest()),
            "nvidia_dit": dict(folder="dit", name="quant.safetensors"),
            "bf16_dit": dict(folder="dit", name="full.safetensors"),
        }
        manifest = patch.object(checks, "WEIGHTS", self.specs)
        manifest.start()
        self.addCleanup(manifest.stop)
        (self.models / "upscale").mkdir()
        (self.models / "dit").mkdir()
        self.up = self.models / "upscale/up.pth"
        self.quant = self.models / "dit/quant.safetensors"
        self.full = self.models / "dit/full.safetensors"

    def test_repair_only_bad_managed_weights_and_verify_replacement(self):
        import numpy as np
        from safetensors.numpy import save

        valid = save({"x": np.arange(4, dtype=np.uint8)})
        self.up.write_bytes(b"wrong")
        self.quant.write_bytes(valid[:-1])
        self.full.write_bytes(b"unrelated profile")
        custom = self.models / "dit/custom.safetensors"
        custom.write_bytes(b"user file")
        self.assertFalse(checks.weight_ready(self.up, self.specs["upscale"]["sha256"]))
        self.assertFalse(checks.weight_ready(self.quant))
        with patch("builtins.print"):
            checks.verify(self.models, "nvidia", prepare=True)
        for path, data in ((self.up, b"wrong"), (self.quant, valid[:-1])):
            self.assertFalse(path.exists())
            backup, = path.parent.glob(path.name + ".invalid-*")
            self.assertEqual(backup.read_bytes(), data)
        self.assertEqual(custom.read_bytes(), b"user file")
        self.assertEqual(self.full.read_bytes(), b"unrelated profile")
        with self.assertRaisesRegex(ValueError, "Run Install again"):
            checks.verify(self.models, "nvidia")
        self.up.write_bytes(b"valid")
        self.quant.write_bytes(valid)
        checks.verify(self.models, "nvidia")
        self.assertTrue(checks.weight_ready(self.quant))

    def test_io_failures_never_trigger_quarantine(self):
        self.up.write_bytes(b"valid")
        with patch.object(checks, "_check", side_effect=PermissionError):
            self.assertFalse(checks.weight_ready(self.up))
            with self.assertRaises(PermissionError):
                checks.verify(self.models, "bf16", prepare=True)
        self.assertEqual(self.up.read_bytes(), b"valid")

    def test_health_rechecks_only_when_file_changes(self):
        self.up.write_bytes(b"valid")
        digest = self.specs["upscale"]["sha256"]
        with patch.object(hashlib, "file_digest", wraps=hashlib.file_digest) as read:
            for _ in range(3):
                self.assertTrue(checks.weight_ready(self.up, digest))
            self.assertEqual(read.call_count, 1)
            self.up.write_bytes(b"truncated")
            self.assertFalse(checks.weight_ready(self.up, digest))
            self.assertEqual(read.call_count, 2)

    def test_mlx_profile_skips_only_the_bf16_qwen(self):
        keys = list(engine46.WEIGHTS)
        shared = [k for k in keys if not k.startswith(("nvidia_", "bf16_"))]
        self.assertEqual([k for k in keys if checks.wanted(k, "nvidia")], ["nvidia_dit", "nvidia_encoder", *shared])
        self.assertEqual([k for k in keys if checks.wanted(k, "bf16")], ["bf16_dit", "bf16_encoder", *shared])
        self.assertEqual([k for k in keys if checks.wanted(k, "mlx")], ["bf16_dit", *shared])

    def test_engine_does_not_advertise_truncated_files(self):
        core = self.models
        node = core / "comfy_extras/nodes_ideogram4.py"
        node.parent.mkdir()
        node.touch()
        for runtime in ("comfy", "mlx"):
            with self.subTest(runtime=runtime), patch.multiple(engine46, MODELS=self.models, CORE=core, PYTHON=node), \
                    patch.object(engine46, "runtime", return_value=runtime), patch("mlx_runtime.verified", return_value=True):
                for spec in engine46.WEIGHTS.values():
                    path = self.models / spec["folder"] / spec["name"]
                    path.parent.mkdir(exist_ok=True)
                    path.write_bytes(b"unfinished")
                self.assertFalse(engine46.available())
