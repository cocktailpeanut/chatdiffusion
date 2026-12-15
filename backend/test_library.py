"""History, upload lifetime and queued turns without writing to the user's library."""
import io
import json
import os
import queue
import tempfile
import time
import unittest
from contextlib import redirect_stderr
from pathlib import Path
from unittest.mock import Mock, patch

from PIL import Image

import library
import server
from job_errors import InferenceError


class LocalService(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(patch.multiple(server, OUTPUT_DIR=self.root, jobs={}, job_queue=queue.Queue(),
                                         job_revision=0, retired_revision=0))

    def http(self, path, data=None, status=200):
        h = object.__new__(server.Handler)
        h.path = path
        h.send_json = Mock()
        if data is None:
            h.do_GET()
        else:
            body = data if isinstance(data, bytes) else json.dumps(data).encode()
            h.rfile = io.BytesIO(body)
            h.headers = {"Content-Length": len(body)}
            h.do_POST()
        code, response = h.send_json.call_args.args
        self.assertEqual(code, status, response)
        return response

    def upload(self, draft=True):
        buf = io.BytesIO()
        Image.new("RGB", (320, 320), "navy").save(buf, format="PNG")
        route = "/upload?draft=1" if draft else "/upload"
        return self.http(route, buf.getvalue())["image_id"]

    def run_turn(self, body, session):
        submitted = self.http("/chat", body)
        self.assertTrue(submitted["item"]["canvas_pending"])
        key = server.job_queue.get_nowait()
        self.assertEqual(submitted["job_id"], key)
        with redirect_stderr(io.StringIO()) as log:
            server.process_job(server.jobs[key], session)
        event = json.loads(log.getvalue())
        self.assertEqual(event["job"], key)
        self.assertNotIn(body["instruction"], log.getvalue())
        self.assertNotIn("reply", event)
        result = self.http("/job/" + key)
        self.assertFalse(result["canvas_pending"])
        self.assertEqual(event["status"], result["status"])
        return key, result


class LibraryTests(LocalService):
    def setUp(self):
        super().setUp()
        self.enterContext(patch.object(server.engine46, "available", return_value=True))

    def test_renderer_is_opt_in_and_constrained_jobs_stay_on_standard(self):
        with patch.object(server.engine46, "mlx_available", return_value=False):
            self.http("/generate", dict(instruction="Train", renderer="mlx"), 400)
            self.assertTrue(server.job_queue.empty())
        base = self.upload() + ".png"
        for options, expected, steps in [
            ({}, "comfy", 6),
            (dict(renderer="mlx"), "mlx", 6),
            (dict(renderer="mlx", lora="adapter"), "comfy", 12),
            (dict(renderer="mlx", selection={}, selection_bounds=[]), "comfy", 12),
            (dict(renderer="mlx", expansion={"left": 32}), "comfy", 12),
        ]:
            with self.subTest(options=options), patch.object(server.engine46, "generate", return_value={}) as generate:
                job = dict(id="a" * 12, status="running", init_image=base, reference_images=[],
                           instruction="Train", width=320, height=320, seed=1, action="edit",
                           edit_size="original", edit_method="edit",
                           lora=None, selection=None, meta={}, effort="fast", requested_freedom="low")
                job.update(options)
                result = server.render_job(job, Mock(), Mock(), Mock())
                self.assertEqual((result["renderer"], result["steps"]), (expected, steps))
                self.assertEqual(generate.call_args.kwargs["backend"], expected)

    def test_optional_model_reservation_released_on_failure_and_success(self):
        with patch.object(server.optional_models, "thinking") as manager:
            self.http("/chat", dict(instruction="Hello", effort="guess"), 400)
            self.http("/models/thinking", dict(action="download"), 415)
            manager.change.assert_not_called()
            manager.acquire.side_effect = ValueError("Not installed")
            self.http("/chat", dict(instruction="Hello", effort="thinking"), 409)
            self.assertTrue(server.job_queue.empty())
            manager.acquire.side_effect = None
            session = Mock()
            session.request.side_effect = [InferenceError("worker_exit", "Stopped"),
                dict(action="chat", decision="chat", reply="Hello", engine="qwen3-vl-thinking")]
            body = dict(instruction="Give me a short greeting", effort="thinking")
            self.assertEqual(self.run_turn(body, session)[1]["status"], "error")
            _, result = self.run_turn(body, session)
            self.assertEqual(result["engine"], "qwen3-vl-thinking")
            self.assertEqual(result["effort"], "thinking")
            self.assertEqual(manager.release.call_count, 2)
            self.assertEqual(session.request.call_args.args[0]["effort"], "thinking")

    def test_only_expired_unsent_browser_uploads_are_reclaimed(self):
        abandoned, sent, fresh = [self.upload() for _ in range(3)]
        retained = self.upload(draft=False)
        old = time.time() - library.DRAFT_LIFETIME - 5
        for key in (abandoned, sent):
            os.utime(self.root / (key + ".draft"), (old, old))
        self.http("/chat", dict(instruction="Describe this", reference_images=[sent + ".png"]))
        library.expire_drafts(self.root)
        self.assertFalse((self.root / (abandoned + ".png")).exists())
        self.assertEqual([p.stem for p in self.root.glob("*.draft")], [fresh])
        for key in (sent, fresh, retained):
            self.assertTrue((self.root / (key + ".png")).exists())

    def test_repair_and_removal_invalidate_cached_history(self):
        key = "a" * 12
        file = self.root / (key + ".json")
        file.write_bytes(b"{unfinished")
        with self.assertLogs(level="WARNING"):
            self.assertEqual(list(library.history(self.root)), [])
        library.save(self.root, dict(id=key, action="chat", reply="Hello"))
        with patch.object(Path, "read_text", autospec=True, side_effect=Path.read_text) as read:
            self.http("/history")["items"][0]["reply"] = "client change"
            self.assertEqual(library.load(self.root, key)["reply"], "Hello")
            read.assert_called_once()
        file.unlink()
        self.assertIsNone(library.load(self.root, key))

    def test_context_skips_old_text_and_preserves_image_slots_after_reload(self):
        first, second = self.upload(), self.upload()
        older = "a" * 12
        Image.new("RGB", (256, 256)).save(self.root / (older + ".png"))
        library.save(self.root, dict(id=older, action="generate", image="result.png", created=1, meta={}))
        parent = older
        for n in range(2, 102):
            key = f"{n:012x}"
            attached = [first + ".png", second + ".png"] if n == 15 else []
            library.save(self.root, dict(id=key, action="chat", created=n, reply="A reply.",
                         meta=dict(parent=parent, attachments=attached, first_number=2)))
            parent = key
        body = dict(meta=dict(parent=parent, attachments=[]), instruction="Why?", mode="auto", seed=1)

        def context():
            with patch.object(server.conversation, "load", wraps=library.load) as read:
                result = server.conversation.context(self.root, body)
                self.assertEqual(read.call_count, 14)  # 12 recent turns and 2 visual turns
            self.assertEqual(len(result["previous"]), 24)
            self.assertEqual(result["active"], older + ".png")
            return result

        before = context()
        library.visual_index.cache_clear()
        self.assertEqual(server.conversation.context(self.root, body), before)
        self.assertEqual(context(), before)
        self.http("/history")
        self.assertEqual(context(), before)
        (self.root / (first + ".png")).unlink()
        self.assertEqual(context()["timeline"], [older + ".png", None, second + ".png"])

    @patch.object(library, "HISTORY_WINDOW", 2)
    def test_history_scans_do_not_evict_recent_records(self):
        for n in range(5):
            key = f"{n:012x}"
            library.save(self.root, dict(id=key, action="chat", reply="Hi", created=n))
            os.utime(self.root / (key + ".json"), (100 + n, 100 + n))
        self.assertEqual(len(list(library.history(self.root))), 5)
        with patch.object(library, "_decode", wraps=library._decode) as read:
            self.assertEqual(len(list(library.history(self.root))), 5)
            self.assertEqual({int(call.args[0].stem, 16) for call in read.call_args_list}, {0, 1, 2})

    def test_discussion_before_an_offer_survives_branch_and_reload(self):
        older, current = self.upload(), self.upload()
        session = Mock()
        session.request.return_value = dict(action="chat", reply="Two alternatives.", decision="critique",
            focus_refs=dict(files=[older + ".png"], labels=[2]))
        key, _ = self.run_turn(dict(instruction="Critique the second image",
                                    reference_images=[current + ".png", older + ".png"]), session)
        branch = self.http("/branch", {"source": key}, status=201)["item"]
        server.jobs.clear()
        session.request.return_value = dict(action="chat", reply="Tighter.", decision="recommend")
        self.run_turn(dict(instruction="Which one?", meta=dict(parent=branch["id"])), session)
        req = session.request.call_args.args[0]
        self.assertEqual(req["focus_refs"], dict(files=[older + ".png"], labels=[2]))
        self.assertEqual(req["active"], current + ".png")
        self.assertIsNone(req["offer"])

    @patch.object(server, "RECENT_FINISHED", 2)
    def test_job_eviction_preserves_active_jobs_and_saved_turns(self):
        active = self.http("/chat", dict(instruction="Queued"))["job_id"]
        server.job_queue.get_nowait()
        stale = self.http("/jobs")["cursor"]
        session = Mock()
        session.request.return_value = dict(action="chat", reply="A sunset", decision="prompt",
                                            offer="generate", proposal="A sunset")
        key, job = self.run_turn(dict(instruction="Write a prompt."), session)
        self.http("/branch", {"source": key}, status=201)
        session.request.side_effect = InferenceError("worker_exit", "Stopped.")
        self.run_turn(dict(instruction="Another prompt."), session)
        self.assertEqual(len(server.jobs), 3)
        self.assertNotIn(key, server.jobs)
        snapshot = self.http("/jobs?after=" + str(stale))
        self.assertTrue(snapshot["history_required"])
        self.assertIn(active, [item["id"] for item in snapshot["items"]])
        next_poll = self.http("/jobs?after=" + str(snapshot["cursor"]))
        self.assertFalse(next_poll["history_required"])
        self.assertEqual(next_poll["items"], [])
        archived = self.http("/job/" + key)
        self.assertEqual(archived["status"], "done")
        self.assertEqual(archived["suggested_actions"], job["suggested_actions"])
        self.assertIn(key, [item["id"] for item in self.http("/history")["items"]])
        self.http("/chat", dict(instruction="Continue", meta=dict(parent=key)))

    def test_image_and_preview_stream_lengths_match(self):
        key = self.upload()
        for suffix, kind in [("", "PNG"), ("?thumbnail=1", "JPEG")]:
            handler = object.__new__(server.Handler)
            handler.path = "/image/" + key + ".png" + suffix
            handler.send_response = Mock()
            headers = {}
            handler.send_header = headers.__setitem__
            handler.end_headers = Mock()
            handler.wfile = io.BytesIO()
            handler.do_GET()
            handler.send_response.assert_called_once_with(200)
            self.assertEqual(int(headers["Content-Length"]), handler.wfile.tell())
            with Image.open(handler.wfile) as decoded:
                self.assertEqual(decoded.format, kind)
                decoded.verify()

    def test_legacy_canvas_and_deleted_uploads(self):
        first, second = self.upload(), self.upload()
        turn, branch = "a" * 12, "b" * 12
        library.save(self.root, dict(id=turn, action="chat", reply="Two images",
                                    meta={"attachments": [first + ".png", second + ".png"]}))
        library.save(self.root, dict(id=branch, action="branch", canvas=first, meta={"parent": turn}))
        for expected in (first, second, None):
            items = self.http("/history")["items"]
            self.assertEqual({i["id"]: i["canvas"] for i in items}, {turn: expected, branch: expected})
            if expected:
                (self.root / (expected + ".png")).unlink()

    def test_proposal_survives_branch_and_reload(self):
        canvas = self.upload()
        files = [canvas + ".png"]
        session = Mock()
        session.request.return_value = dict(action="chat", reply="Short answer", decision="followup",
            offer="edit", proposal="Warm up the lights", offer_refs=dict(files=files, labels=[1]))
        key, result = self.run_turn(dict(instruction="My private request", reference_images=files), session)
        self.assertEqual(result["canvas"], canvas)
        self.assertEqual(result["decision"], "followup")
        suggestions = [{"type": "edit", "instruction": "Warm up the lights"}]
        self.assertEqual(result["suggested_actions"], suggestions)
        self.assertEqual(self.http("/jobs")["items"][0]["suggested_actions"], suggestions)
        branch = self.http("/branch", {"source": key}, status=201)["item"]
        self.assertEqual(branch["canvas"], canvas)
        server.jobs.clear()
        for item in self.http("/history")["items"]:
            self.assertEqual(item["canvas"], canvas)
            if item["id"] == key:
                self.assertEqual(item["suggested_actions"], suggestions)
        body = dict(instruction="Apply these changes", meta=dict(parent=branch["id"]), mode="edit", accept_offer=True)
        self.http("/chat", dict(body, accept_offer="yes"), status=400)
        self.http("/chat", dict(body, mode="chat"), status=400)
        self.http("/chat", dict(body, meta={}), status=400)
        session.request.return_value = dict(action="edit", decision="accept", images=files,
                                            instruction="Warm up the lights")
        with patch.object(server.engine46, "generate", return_value={}) as render:
            child, result = self.run_turn(body, session)
        req = session.request.call_args.args[0]
        self.assertEqual(req["proposal"], "Warm up the lights")
        self.assertTrue(req["accept_offer"])
        self.assertEqual(req["focus_refs"]["files"], files)
        self.assertEqual(render.call_args.kwargs["init_image"], str(self.root / files[0]))
        self.assertEqual(result["canvas"], child)
        self.assertEqual(result["decision"], "accept")

    def test_picker_actions_survive_reload_and_exclude_other_inputs(self):
        ids = [self.upload(), self.upload()]
        files = [key + ".png" for key in ids]
        session = Mock()
        session.request.return_value = dict(action="chat", reply="Which image?", decision="edit",
                                            choices=files, pending_instruction="Replace the background.")
        key, result = self.run_turn(dict(instruction="Change this background", reference_images=files), session)
        choices = [{"type": "select_image", "image_id": value} for value in ids]
        self.assertEqual(result["suggested_actions"], choices)
        server.jobs.clear()
        self.assertEqual(self.http("/history")["items"][0]["suggested_actions"], choices)
        body = dict(instruction="Image 2", meta=dict(parent=key), choice_id=ids[1])
        for extra in (dict(choice_id=True), dict(meta={}), dict(mode="edit"), dict(accept_offer=True),
                      dict(reference_images=files)):
            self.http("/chat", dict(body, **extra), status=400)
        session.request.return_value = dict(action="chat", reply="Received", decision="picker")
        self.run_turn(body, session)
        request = session.request.call_args.args[0]
        self.assertEqual(request["choice_id"], ids[1])
        self.assertEqual(request["choices"], files)
        self.assertEqual(request["pending_instruction"], "Replace the background.")

    def test_failed_optional_check_preserves_only_completed_replies(self):
        for phase, status in [("reply", "error"), ("actions", "done")]:
            def interrupted(request, *, on_phase, on_text):
                on_phase("reply")
                on_text("A red ball on a table.")
                on_phase(phase)
                raise InferenceError("worker_exit", "Worker stopped.")

            session = Mock()
            session.request.side_effect = interrupted
            key, job = self.run_turn(dict(instruction="Write an image prompt"), session)
            self.assertEqual(job["status"], status)
            saved = library.load(self.root, key)
            if status == "done":
                self.assertEqual(saved["reply"], "A red ball on a table.")
                self.assertEqual(job["suggested_actions"], [])
                self.assertEqual(server.jobs[key]["action_check_error"], "worker_exit")
            else:
                self.assertIsNone(saved)
                self.assertEqual(job["error_code"], "worker_exit")

    def test_retry_is_identical_across_status_endpoints(self):
        session = Mock()
        session.request.return_value = dict(action="generate", decision="generate", instruction="A cat", images=[])
        with patch.object(server.engine46, "generate", side_effect=InferenceError("out_of_memory", "Insufficient memory")):
            key, result = self.run_turn(dict(instruction="Render a cat"), session)
        item, = self.http("/jobs")["items"]
        self.assertEqual(item["id"], key)
        self.assertEqual(item["error_code"], "out_of_memory")
        self.assertEqual(item["retry"], result["retry"])
        self.assertLess(result["retry"]["changes"]["width"], 1024)
        self.assertEqual(self.http("/history")["items"], [])


@unittest.skipUnless(os.environ.get("CHATDIFFUSION_RENDER") == "1", "requires local image models")
class LiveConversationTests(LocalService):
    def test_idea_to_approved_edit(self):
        session = server.InferenceSession()
        self.addCleanup(session.close)

        def turn(text, parent=None, **options):
            body = dict(instruction=text, meta={"parent": parent}, seed=42, width=512, height=512, **options)
            key, job = self.run_turn(body, session)
            self.assertEqual(job["status"], "done", job.get("error"))
            if job["action"] == "chat":
                self.assertEqual([button["type"] for button in job["suggested_actions"]],
                                 [job["offer"]] if job["offer"] else [])
            return library.load(self.root, key)

        ideas = turn("Give me three ideas for a travel poster. Keep each idea to one short line.")
        proposal = turn("Write a one sentence image prompt for the second one.", ideas["id"])
        self.assertEqual(proposal["offer"], "generate")
        original = turn("Generate it.", proposal["id"])
        self.assertEqual(original["meta"]["render_prompt"], proposal["reply"])
        review = turn("What would you improve about this image? Give one short suggestion.", original["id"])
        self.assertEqual(review["canvas"], original["id"])
        self.assertEqual(review["offer"], "edit")
        explanation = turn("Why would that help? Explain in a sentence.", review["id"])
        self.assertEqual(explanation["meta"].get("proposal"), review["reply"], explanation["reply"])
        edit = turn("Apply those changes.", explanation["id"], mode="edit", accept_offer=True)
        self.assertEqual(edit["init_image"], original["id"] + ".png")
        self.assertIn(review["reply"], edit["meta"]["render_prompt"])
        for item in (original, edit):
            with Image.open(self.root / (item["id"] + ".png")) as image:
                self.assertEqual(image.size, (512, 512))
                self.assertTrue(any(lo != hi for lo, hi in image.getextrema()))


if __name__ == "__main__":
    unittest.main()
