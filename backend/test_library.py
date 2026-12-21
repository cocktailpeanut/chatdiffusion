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

    @staticmethod
    def render_image(**options):
        Image.new("RGB", (options["width"], options["height"])).save(options["output_path"])
        return {}

    def run_turn(self, body, session):
        submitted = self.http("/chat", body)
        self.assertTrue(submitted["item"]["canvas_pending"])
        key = server.job_queue.get_nowait()
        self.assertEqual(submitted["job_id"], key)
        with redirect_stderr(io.StringIO()) as log:
            server.process_job(server.jobs[key], session)
        event = json.loads(log.getvalue())
        self.last_event = event
        self.assertEqual(event["job"], key)
        # A picker answer like 1 also occurs in timestamps and hex job IDs.
        self.assertNotIn("instruction", event)
        self.assertNotIn("message", event)
        self.assertNotIn(json.dumps(body["instruction"]), log.getvalue())
        if not body["instruction"].isdecimal():
            # A short reply can be part of a fixed field name (e.g. last_phase).
            # Check the actual values for embedded prompt text, including nested data.
            def check_values(value):
                if isinstance(value, str):
                    self.assertNotIn(body["instruction"], value)
                elif isinstance(value, (dict, list)):
                    for item in value.values() if isinstance(value, dict) else value:
                        check_values(item)
            check_values(event)
        self.assertNotIn("reply", event)
        result = self.http("/job/" + key)
        self.assertFalse(result["canvas_pending"])
        self.assertEqual(event["status"], result["status"])
        return key, result


class LibraryTests(LocalService):
    def setUp(self):
        super().setUp()
        self.enterContext(patch.object(server.engine46, "available", return_value=True))

    def test_the_platform_sets_the_runtime_for_every_job(self):
        base = self.upload() + ".png"
        for runtime, other in (("comfy", "mlx"), ("mlx", "comfy")):
            with patch.object(server.engine46, "runtime", return_value=runtime):
                self.http("/generate", dict(instruction="Train", renderer=other), 400)
                self.assertTrue(server.job_queue.empty())
                # A job saved on the other runtime, such as a Mac job from before MLX, renders on this one.
                for options, steps in [({}, 6), (dict(renderer=other), 6), (dict(lora="adapter"), 12),
                                       (dict(selection={}, selection_bounds=[]), 12), (dict(expansion={"left": 32}), 12)]:
                    with self.subTest(runtime=runtime, options=options), \
                            patch.object(server.engine46, "generate", return_value={}) as generate:
                        job = dict(id="a" * 12, status="running", init_image=base, reference_images=[],
                                   instruction="Train", width=320, height=320, seed=1, action="edit",
                                   edit_size="original", edit_method="edit",
                                   lora=None, selection=None, meta={}, effort="fast", requested_freedom="low")
                        job.update(options)
                        result = server.render_job(job, Mock(), Mock(), Mock())
                        self.assertEqual((result["renderer"], result["steps"]), (runtime, steps))
                        self.assertEqual(generate.call_args.kwargs["backend"], runtime)

    def test_structured_jobs_require_permission_and_dispatch_once(self):
        with patch.object(server.engine46, "generate", side_effect=self.render_image) as render:
            for allowed in (False, True):
                key = self.http("/generate", dict(instruction="A lake.", width=320, height=320))["job_id"]
                self.assertEqual(key, server.job_queue.get_nowait())
                job = server.jobs[key]
                if not allowed:
                    del job["meta"]["permission"]
                with self.subTest(authorized=allowed), redirect_stderr(io.StringIO()):
                    server.process_job(job, Mock())
                    server.process_job(job, Mock())
                    if not allowed:
                        render.assert_not_called()
                        self.assertEqual(job["status"], "error")
                        self.assertFalse((self.root / (key + ".png")).exists())
                    else:
                        render.assert_called_once()
                        self.assertEqual(library.load(self.root, key)["meta"]["permission"], "authorized")
                render.reset_mock()

    def test_a_worker_answer_cannot_render_unknown_pictures_or_an_empty_instruction(self):
        source, stranger = self.upload() + ".png", self.upload() + ".png"
        for bad in (dict(images=[stranger]), dict(images=[]), dict(images=[source, source]), dict(instruction=" "),
                    dict(action="upscale")):
            with self.subTest(bad=bad), patch.object(server.engine46, "generate") as render:
                session = Mock()
                session.request.return_value = dict(dict(action="edit", decision="change", images=[source],
                                                         instruction="Change contrast."), **bad)
                _, result = self.run_turn(dict(instruction="Adjust contrast.", reference_images=[source]), session)
                self.assertEqual(result["status"], "error")
                render.assert_not_called()
                self.assertNotIn("retry_of", result)

    def test_a_reply_in_words_is_never_allowed_to_render(self):
        session = Mock()
        session.request.return_value = dict(action="chat", decision="words", reply="A lake at dawn.", offer="generate")
        with patch.object(server.engine46, "generate") as render:
            key, result = self.run_turn(dict(instruction="Describe a lake."), session)
            self.assertEqual(result["status"], "done")
            self.assertNotIn("permission", library.load(self.root, key)["meta"])
            job = dict(server.jobs[key], status="queued", action="generate", instruction="A lake.", resolved=True)
            with redirect_stderr(io.StringIO()):
                server.process_job(job, Mock())
            self.assertEqual(job["status"], "error")
            render.assert_not_called()

    def test_editor_chat_and_saved_history_share_image_numbers(self):
        a, text = "a"*12, "b"*12
        name = a + ".png"
        Image.new("RGB", (320, 320)).save(self.root / name)
        library.save(self.root, dict(id=a, action="generate", image="/image/"+name, meta={}))
        library.save(self.root, dict(id=text, action="chat", reply="Looks good.", meta=dict(parent=a)))
        session = Mock()
        session.request.return_value = dict(decision="change", action="edit", images=[name], instruction="Darken it.")

        for route in ("editor", "chat", "saved"):
            with self.subTest(route=route), patch.object(server.engine46, "generate", side_effect=self.render_image):
                body = dict(instruction="Darken it.", meta=dict(parent=text))
                if route == "chat":
                    session.reset_mock()
                    key, _ = self.run_turn(body, session)
                    self.assertEqual(session.request.call_count, 1)
                    self.assertEqual(library.load(self.root, key)["meta"]["permission"], "authorized")
                elif route == "editor":
                    key = self.http("/edit", dict(body, init_image=name))["job_id"]
                    self.assertEqual(server.job_queue.get_nowait(), key)
                    with redirect_stderr(io.StringIO()):
                        server.process_job(server.jobs[key], session)
                    self.assertEqual(server.jobs[key]["meta"]["attachments"], [])
                    self.assertEqual(session.request.call_count, 1)
                    self.assertEqual(session.request.call_args.args[0]["pinned"], name)
                    self.assertEqual(server.jobs[key]["meta"]["permission"], "authorized")
                else:
                    key = "d"*12
                    Image.new("RGB", (320, 320)).save(self.root / (key+".png"))
                    library.save(self.root, dict(id=key, action="edit", image="/image/"+key+".png",
                                                 init_image=name, meta=dict(parent=text)))
                saved = (self.root / (key+".json")).read_bytes()
                server.jobs.clear()
                branch = server.create_branch(dict(source=key))["item"]["id"]
                for tip in (key, branch):
                    req = server.conversation.context(self.root, dict(instruction="Edit image 2.", mode="auto",
                        seed=1, meta=dict(parent=tip, attachments=[])))
                    self.assertEqual(req["timeline"], [name, key+".png"])
                    self.assertEqual(server.conversation.pictures(req), [name, key+".png"])
                entry = next(i for i in self.http("/history")["items"] if i["id"] == key)
                self.assertEqual(entry["meta"]["attachments"], [])
                self.assertEqual((self.root / (key+".json")).read_bytes(), saved)

    def test_replaying_an_explicit_edit_reuses_the_authorized_plan(self):
        base = "a"*12 + ".png"
        Image.new("RGB", (896, 896)).save(self.root / base)
        body = dict(init_image=base, instruction="Darker", seed=321, edit_size="standard")
        session = Mock()
        session.request.return_value = dict(decision="change", action="edit", instruction="Darker", images=[base])
        def run(**options):
            key = self.http("/edit", dict(body, **options))["job_id"]
            self.assertEqual(server.job_queue.get_nowait(), key)
            with redirect_stderr(io.StringIO()):
                server.process_job(server.jobs[key], session)
            return server.public_job(server.jobs[key])

        with patch.object(server.engine46, "generate", side_effect=InferenceError("out_of_memory", "test")):
            failed = run()
        self.assertEqual(failed["status"], "error")
        with patch.object(server.engine46, "generate", side_effect=self.render_image) as render:
            retried = run(**failed["retry"]["changes"], seed=900)
        self.assertEqual(retried["status"], "done", retried.get("error"))
        self.assertEqual(session.request.call_count, 1)
        self.assertEqual((retried["seed"], retried["width"]), (321, 512))
        self.assertEqual(render.call_args.kwargs["prompt"], body["instruction"])

    def test_missing_result_keeps_its_place_in_history(self):
        a, b, c = [x*12 for x in "abc"]
        for key, parent in [(a,None),(b,a),(c,b)]:
            if key != b:
                (self.root / (key+".png")).touch()
            library.save(self.root, dict(id=key, image="/image/"+key+".png", action="edit",
                                         meta=dict(parent=parent, message="A change")))
        history = {i["id"]: i for i in self.http("/history")["items"]}
        self.assertEqual(set(history), {a,b,c})
        self.assertEqual(history[c]["meta"]["parent"], b)
        self.assertEqual(history[b]["meta"]["parent"], a)
        self.assertTrue(history[b]["image_missing"])
        self.assertFalse(history[b].get("image"))
        self.assertIsNone(history[b]["canvas"])
        req = server.conversation.context(self.root, dict(instruction="Change image 3.", mode="auto",
            seed=1, meta=dict(parent=c, attachments=[])))
        self.assertEqual(req["timeline"], [a+".png",None,c+".png"])
        # Pictures are named by id, so a missing file leaves no gap to keep.
        self.assertEqual(req["timeline"], [a+".png",None,c+".png"])
        self.assertEqual(server.conversation.pictures(req), [a+".png",c+".png"])
        (self.root / (b+".png")).touch()
        self.assertTrue(next(i for i in self.http("/history")["items"] if i["id"] == b)["image"])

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

    @patch.object(server, "RECENT_FINISHED", 2)
    def test_job_eviction_preserves_active_jobs_and_saved_turns(self):
        active = self.http("/chat", dict(instruction="Queued"))["job_id"]
        server.job_queue.get_nowait()
        stale = self.http("/jobs")["cursor"]
        session = Mock()
        session.request.return_value = dict(action="chat", reply="A sunset", decision="words")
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
        self.assertEqual(archived["reply"], "A sunset")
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

    def test_a_reply_interrupted_while_being_written_is_not_saved(self):
        def interrupted(request, *, on_phase, on_text):
            on_phase("reply")
            on_text("A red ball on a table.")
            raise InferenceError("worker_exit", "Worker stopped.")

        session = Mock()
        session.request.side_effect = interrupted
        key, job = self.run_turn(dict(instruction="Write an image prompt"), session)
        self.assertEqual((job["status"], job["error_code"]), ("error", "worker_exit"))
        self.assertIsNone(library.load(self.root, key))

    def test_unchanged_edits_report_exact_pixel_equality_in_jobs_and_history(self):
        source = self.upload()
        name = source + ".png"
        session = Mock()
        session.request.side_effect = lambda *a, **kw: dict(action="edit", decision="edit", instruction="Darken it.", images=[name])
        with patch.object(server.engine46, "generate") as renderer:
            _, rejected = self.run_turn(dict(instruction="Darken it.", meta=dict(attachments=[name])), session)
            self.assertEqual(rejected["status"], "error")
            renderer.assert_not_called()
        for same in (True, False):
            def render(**params):
                image = Image.new("RGB", (320, 320), "navy")
                if not same:
                    image.putpixel((0, 0), (0, 0, 127))
                image.save(params["output_path"], compress_level=1)
                return {}
            with self.subTest(same=same), patch.object(server.engine46, "generate", side_effect=render):
                key, result = self.run_turn(dict(instruction="Darken it.", seed=321,
                                                 reference_images=[name]), session)
                self.assertEqual(result["status"], "done", result.get("error"))
                self.assertEqual(result["seed"], 321)
                self.assertIs(result.get("unchanged", False), same)
                for endpoint in ("/jobs", "/history"):
                    record = next(entry for entry in self.http(endpoint)["items"] if entry["id"] == key)
                    self.assertIs(record.get("unchanged", False), same)

    def test_render_must_publish_the_expected_image_before_success(self):
        session = Mock()
        session.request.side_effect = lambda *a, **kw: dict(action="generate", decision="generate", instruction="A cat", images=[])
        for output in ("absent", "truncated", "wrong size", "ok"):
            def render(**params):
                file = Path(params["output_path"])
                if output == "truncated":
                    file.write_bytes(b"\x89PNG")
                elif output != "absent":
                    size = 320 if output == "ok" else 128
                    Image.new("RGB", (size, size)).save(file)
                return {}

            with self.subTest(output=output), patch.object(server.engine46, "generate", side_effect=render):
                key, result = self.run_turn(dict(instruction="Make a cat", seed=123, width=320, height=320), session)
                if output == "ok":
                    self.assertEqual(result["status"], "done")
                    self.assertTrue(library.load(self.root, key)["image"])
                else:
                    self.assertEqual(result["status"], "error")
                    self.assertIsNone(result["image_url"])
                    self.assertIsNone(library.load(self.root, key))
                    self.assertEqual(result["seed"], 123)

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
    def test_one_real_conversation_runs_from_idea_to_edit(self):
        """Every step works with the real models. Whether each message is read as intended is
        measured separately, on messages the prompts were not written against."""
        session = server.InferenceSession()
        self.addCleanup(session.close)

        def turn(text, parent=None, **options):
            body = dict(instruction=text, meta={"parent": parent}, seed=42, width=512, height=512, **options)
            key, job = self.run_turn(body, session)
            self.assertEqual(job["status"], "done", job.get("error"))
            return library.load(self.root, key)

        prompt = turn("Write a one sentence image prompt for a travel poster of a lighthouse.", mode="chat")
        self.assertEqual(prompt["action"], "chat")
        original = turn("A travel poster of a lighthouse at dawn.", prompt["id"], mode="generate")
        self.assertEqual(original["action"], "generate")
        review = turn("What would you improve about this image? Give one short suggestion.", original["id"], mode="chat")
        self.assertEqual(review["canvas"], original["id"])
        edit = turn("Make the sky a little warmer.", review["id"], mode="edit")
        self.assertEqual(edit["init_image"], original["id"] + ".png")
        with Image.open(self.root / edit["init_image"]) as before, Image.open(self.root / (edit["id"] + ".png")) as after:
            self.assertEqual(edit.get("unchanged", False), before.tobytes() == after.tobytes())
        for item in (original, edit):
            with Image.open(self.root / (item["id"] + ".png")) as image:
                self.assertEqual(image.size, (512, 512))
                self.assertTrue(any(lo != hi for lo, hi in image.getextrema()))


if __name__ == "__main__":
    unittest.main()
