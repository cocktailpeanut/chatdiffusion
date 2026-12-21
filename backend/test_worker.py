"""Exercise real worker pipes and recovery without importing a model."""

import os
import subprocess
import sys
import tempfile
import time
import unittest
from functools import partial
from pathlib import Path
from unittest.mock import Mock, patch

from PIL import Image

import engine46
import image_actions
import render_process
from job_errors import InferenceError, describe_failure, failure_code


# Run the production worker loop with tiny stand-ins for the GPU calls.
WORKER_STUB = r"""
import atexit, contextlib, os, sys, time, types
import conversation, engine46

sys.modules["torch"] = types.SimpleNamespace(inference_mode=contextlib.nullcontext)
engine46.configure = lambda: None
engine46.load_encoder = lambda: []

def respond(encoder, req, phase, stream, *, writer=None):
    phase("reply")
    if req.get("stall"):
        time.sleep(60)
    if req.get("slow"):
        for _ in range(3):
            time.sleep(0.45)
            stream("working")
    if req.get("crash"):
        os._exit(23)
    if req.get("fail"):
        atexit.register(print, "Cleanup done.")
        raise MemoryError("allocation failed")
    os.write(1, b'["error", "not-a-code", "not an event"]\n')
    os.write(2, b'\xff\xfe\n')
    encoder.append(req["message"])
    stream(req["message"])
    return {"turns": len(encoder)}

def render(req, budget, state, phase, progress):
    phase("render")
    progress(1, 2)
    if req.get("crash"):
        os._exit(23)
    return {"turns": len(state["encoder"])}

conversation.respond = respond
engine46.render = render
engine46.main()
"""

# The Apple Silicon worker: anything it starts must stop with it.
MAC_STUB = r"""
import json, os, subprocess, sys, time
for line in sys.stdin:
    req = json.loads(line)
    # Like mac_engine.main, keep the protocol pipe private to the worker.
    child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(10)"], stdout=subprocess.DEVNULL)
    print(json.dumps(["phase", "mac"]), flush=True)
    print(json.dumps(["progress", child.pid, 0]), flush=True)
    if req.get("crash"):
        os._exit(23)
    child.wait()
"""


class WorkerTests(unittest.TestCase):
    def setUp(self):
        root = tempfile.TemporaryDirectory()
        self.addCleanup(root.cleanup)
        script = Path(root.name) / "worker.py"
        backend = str(Path(__file__).resolve().parent)
        script.write_text(f"import sys\nsys.path.insert(0, {backend!r})\n" + WORKER_STUB, encoding="utf-8")
        mac = Path(root.name) / "mac.py"
        mac.write_text(MAC_STUB, encoding="utf-8")
        self.enterContext(patch.multiple(render_process, WORKER=script, PYTHON=sys.executable,
                                         MAC_WORKER=mac, MAC_PYTHON=sys.executable))
        self.diagnostics = self.enterContext(tempfile.TemporaryFile())
        self.enterContext(patch.object(subprocess, "Popen", partial(subprocess.Popen, stderr=self.diagnostics)))
        self.session = render_process.InferenceSession(timeout=15)
        self.addCleanup(self.session.close)

    def talk(self, **settings):
        return self.session.request(dict(operation="talk", message="A\nB", **settings),
                                    on_phase=Mock(), on_text=Mock())

    def test_diagnostic_noise_is_separate_and_chat_hands_encoder_to_render(self):
        stream = Mock()
        reply = self.session.request(dict(operation="talk", message="A\nB"), on_phase=Mock(), on_text=stream)
        stream.assert_called_once_with("A\nB")
        self.assertEqual(reply, {"turns": 1})
        self.assertEqual(self.talk(), {"turns": 2})
        progress = Mock()
        result = self.session.request({}, on_phase=Mock(), on_progress=progress)
        self.assertEqual(result, {"turns": 2})
        progress.assert_called_once_with(1, 2)
        self.assertIsNone(self.session.proc)
        self.diagnostics.seek(0)
        self.assertIn(b"not an event", self.diagnostics.read())

    def test_timeout_restarts_for_next_request(self):
        self.talk()
        proc = self.session.proc
        self.session.timeout = 0.4
        with self.assertRaises(InferenceError) as caught:
            self.talk(stall=True)
        self.assertEqual(caught.exception.code, "worker_timeout")
        self.assertIsNotNone(proc.poll())
        self.session.timeout = 15
        self.assertEqual(self.talk(), {"turns": 1})

    @unittest.skipUnless(sys.platform == "darwin", "The Apple Silicon worker has a private process group on macOS")
    def test_mac_worker_failure_stops_everything_it_started(self):
        self.talk()
        standard = self.session.proc
        for crash, code in [(False, "worker_timeout"), (True, "worker_exit")]:
            with self.subTest(code=code):
                self.session.timeout = 1
                phase, progress = Mock(), Mock()
                with self.assertRaises(InferenceError) as caught:
                    self.session.request(dict(operation="talk", backend="mlx", crash=crash),
                                         on_phase=phase, on_progress=progress)
                self.assertEqual(caught.exception.code, code)
                # The request went to the Apple Silicon worker, which replaced the standard one.
                phase.assert_called_once_with("mac")
                self.assertIsNotNone(standard.poll())
                child = progress.call_args.args[0]
                for _ in range(50):
                    try:
                        os.kill(child, 0)
                    except ProcessLookupError:
                        break
                    time.sleep(0.02)
                else:
                    self.fail("The MLX sampler survived the worker")
                self.session.timeout = 15
                self.assertEqual(self.talk(), {"turns": 1})

    def test_progress_extends_timeout_for_a_slow_request(self):
        self.talk()
        self.session.timeout = 1
        self.assertEqual(self.talk(slow=True), {"turns": 2})

    def test_worker_exit_and_error_do_not_poison_next_request(self):
        for setting, code, detail in [("crash", "worker_exit", "reply"),
                                      ("fail", "out_of_memory", "allocation failed")]:
            with self.assertRaises(InferenceError) as caught:
                self.talk(**{setting: True})
            self.assertEqual(caught.exception.code, code)
            self.assertIn(detail, str(caught.exception))
            self.assertIsNone(self.session.proc)
            self.assertEqual(self.talk(), {"turns": 1})

    def test_exit_mid_render_clears_worker_and_next_job_can_run(self):
        progress = Mock()
        with self.assertRaises(InferenceError) as caught:
            self.session.request({"crash": True}, on_phase=Mock(), on_progress=progress)
        progress.assert_called_once_with(1, 2)
        self.assertEqual(caught.exception.code, "worker_exit")
        self.assertIsNone(self.session.proc)
        self.assertEqual(self.talk(), {"turns": 1})

    def test_timeout_setting_rejects_disabled_and_invalid_values(self):
        for value in ["-1", "0", "oops", "inf", "nan"]:
            with patch.dict(os.environ, CHATDIFFUSION_WORKER_TIMEOUT=value):
                self.assertEqual(render_process.InferenceSession().timeout, 900)
        with patch.dict(os.environ, CHATDIFFUSION_WORKER_TIMEOUT="1800"):
            self.assertEqual(render_process.InferenceSession().timeout, 1800)


class RecoveryTests(unittest.TestCase):
    def setUp(self):
        root = tempfile.TemporaryDirectory()
        self.addCleanup(root.cleanup)
        self.root = Path(root.name)
        self.source = "a" * 12 + ".png"
        Image.new("RGB", (1024, 1024)).save(self.root / self.source)
        self.job = dict(action="edit", edit_method="edit", edit_size="original",
                        width=1024, height=1024, init_image=self.source, reference_images=[])

    def test_reference_limit_cannot_be_solved_by_smaller_canvas(self):
        extra = "b" * 12 + ".png"
        Image.new("RGB", (768, 1024)).save(self.root / extra)
        self.job["reference_images"] = [extra] * 28
        with self.assertRaises(InferenceError) as caught:
            engine46.check_edit_tokens([(1024, 1024)] + [(768, 1024)] * 28, None)
        failure = describe_failure(self.job, caught.exception, self.root)
        self.assertEqual(failure["error_code"], "reference_limit")
        self.assertNotIn("retry", failure)
        # With two fewer references, the smaller suggestion fits.
        self.job["reference_images"] = [extra] * 26
        retry = describe_failure(self.job, caught.exception, self.root)["retry"]
        self.assertEqual(retry, dict(width=512, height=512, changes={"edit_size": "small"}))

    def test_budget_and_memory_errors_are_distinct(self):
        with self.assertRaises(InferenceError) as caught:
            engine46.check_edit_tokens([(2368, 2976)], engine46.LOW_MEMORY_BUDGET)
        self.assertEqual(failure_code(caught.exception), "memory_budget")
        self.assertEqual(failure_code(MemoryError()), "out_of_memory")
        self.assertEqual(failure_code(ValueError("out of memory")), "invalid_request")
        self.assertNotIn("retry", describe_failure(self.job, RuntimeError("out of memory"), self.root))

    def test_small_retry_uses_the_same_sizing_as_the_renderer(self):
        Image.new("RGB", (1533, 900)).save(self.root / self.source)
        failure = describe_failure(self.job, MemoryError(), self.root)
        retry = failure["retry"]
        self.assertEqual((retry["width"], retry["height"]), engine46.canvas_size(1533, 900, "small"))
        for kwargs in [dict(selection={"mask": "x"}), dict(variation=True), dict(edit_size="small")]:
            self.assertNotIn("retry", describe_failure(dict(self.job, **kwargs), MemoryError(), self.root))
        self.assertNotIn("retry", describe_failure(self.job, MemoryError(), self.root / "missing"))

    def test_smaller_upscale_and_generation(self):
        upscale = dict(self.job, action="upscale", edit_method="upscale", factor=4, width=4096, height=4096)
        self.assertEqual(describe_failure(upscale, MemoryError(), self.root)["retry"],
                         dict(width=2048, height=2048, changes={"factor": 2}))
        create = dict(action="generate", mode="auto", width=1344, height=768)
        self.assertEqual(describe_failure(create, MemoryError(), self.root)["retry"],
                         dict(width=672, height=384, changes={"width": 672, "height": 384}))
        create.update(width=672, height=384)
        self.assertNotIn("retry", describe_failure(create, MemoryError(), self.root))

    def test_native_upscales_stitch_odd_edges_without_resampling(self):
        source = Image.radial_gradient("L").resize((403, 321)).convert("RGB")
        for factor in (2, 4):
            areas = []
            progress = Mock()

            def render(crop):
                areas.append(crop.width * crop.height)
                return crop.resize((crop.width * factor, crop.height * factor), Image.Resampling.NEAREST)

            tiled = image_actions.upscale_tiles(source, factor, render, progress)
            self.assertGreater(len(areas), 1)
            self.assertLess(max(areas), source.width * source.height)
            progress.assert_called_with(len(areas), len(areas))
            self.assertEqual(tiled, render(source))
        with self.assertRaisesRegex(ValueError, "tile dimensions"):
            image_actions.upscale_tiles(source, 2, lambda crop: crop, Mock())
