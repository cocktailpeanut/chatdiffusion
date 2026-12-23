"""Image actions work from immutable history. These tests do not require weights or a GPU."""
import json
import queue
import tempfile
import unittest
from io import BytesIO
from pathlib import Path
from unittest.mock import Mock, patch

from PIL import Image, ImageChops

import engine46
import image_actions as actions
import server


class ImageActionsTests(unittest.TestCase):
    def test_contract_no_semantic_switches_on_edit_worker_requests(self):
        for prompt, refs in [("make it studio ghibli style", []), ("Paint it as a woodcut.", []),
                             ("Replace the subject but keep the hat.", ["b.png"]), ("Adjust the sky.", [])]:
            session = Mock()
            engine46.generate(prompt=prompt, width=672, height=384, seed=42, output_path="out.png",
                              init_image="a.png", reference_images=refs, session=session,
                              on_progress=Mock(), on_phase=Mock())
            request = session.request.call_args.args[0]
            self.assertEqual(request["prompt"], prompt)
            self.assertEqual(request["reference"], "a.png")
            self.assertEqual(request["extra_references"], refs)
            self.assertTrue(set(request).isdisjoint({"redraw", "subject_replacement", "style_reference"}))

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.id = "b" * 12
        self.size = (403, 529)
        self.file = self.root / (self.id + ".png")
        self.image = Image.new("RGB", self.size, "#ff7e41")
        self.image.putpixel((24, 12), (16, 33, 237))
        self.image.save(self.file)
        self.item = dict(id=self.id, engine="ideogram4.6", image="/image/" + self.file.name,
                         action="generate", width=403, height=529, seed=14,
                         meta=dict(message="A cup", parent=None),
                         caption=dict(high_level_description="A cup", elements=[{"color": "blue"}]),
                         creative_freedom="low")
        self.save()

    def save(self, **changes):
        self.file.with_suffix(".json").write_text(json.dumps(dict(self.item, **changes)), encoding="utf-8")

    def request(self, route, **data):
        return actions.requests_for(self.root, route, dict(image_id=self.id, **data))

    def post(self, path, **body):
        encoded = json.dumps(body).encode()
        handler = object.__new__(server.Handler)
        handler.rfile = BytesIO(encoded)
        handler.path = path
        handler.headers = {"Content-Length": len(encoded)}
        handler.send_json = Mock()
        with patch.object(engine46, "available", return_value=True), \
                patch.multiple(server, OUTPUT_DIR=str(self.root), jobs={}, job_queue=queue.Queue(), job_revision=0):
            handler.do_POST()
            return handler.send_json.call_args.args

    def test_edit_preserves_dimensions_by_default(self):
        for values, size in (({}, "auto"), ({"edit_size": "original"}, "original")):
            code, result = self.post("/edit", init_image=self.file.name, instruction="Change the sky", **values)
            self.assertEqual(code, 200)
            item = result["item"]
            self.assertEqual((item["width"], item["height"]), self.size)
            self.assertEqual(item["edit_size"], size)
        _, chat = self.post("/chat", instruction="Edit the photo", reference_images=[self.file.name])
        self.assertEqual(chat["item"]["edit_size"], "auto")
        _, standard = self.post("/edit", init_image=self.file.name, instruction="Edit", edit_size="standard")
        self.assertEqual(standard["item"]["edit_size"], "standard")

    def test_a_larger_picture_is_edited_at_the_largest_canvas_by_default(self):
        # The page's editFit gives the same sizes (app/test/client-state.test.mjs).
        for own, fitted in (((1344, 768), (1344, 768)), ((1536, 1536), (1536, 1536)), ((5376, 3072), (2032, 1161)),
                            ((4032, 3024), (1774, 1330)), ((6000, 4000), (1881, 1254))):
            self.assertEqual(engine46.canvas_size(*own, "auto"), fitted)
        self.assertEqual(engine46.canvas_size(5376, 3072, "original"), (5376, 3072))
        # Past Ideogram's own limit, a picture can still be edited at the default size.
        with self.assertRaises(ValueError):
            engine46.canvas_size(6000, 4000, "original")
        with self.assertRaises(ValueError):
            engine46.canvas_size(12000, 1500, "auto")
        # A 4x upscale of a 16:9 picture, as the Upscale button makes it.
        Image.new("RGB", (5376, 3072), "#ff7e41").save(self.file)
        _, default = self.post("/edit", init_image=self.file.name, instruction="Change the sky")
        self.assertEqual((default["item"]["width"], default["item"]["height"]), (2032, 1161))
        _, full = self.post("/edit", init_image=self.file.name, instruction="Change the sky", edit_size="original")
        self.assertEqual((full["item"]["width"], full["item"]["height"]), (5376, 3072))

    def test_scale_and_size_limits(self):
        for factor in (2, 4):
            self.assertEqual(actions.upscale_size(self.size, factor), (403*factor, 529*factor))
        for wrong in (True, 1, 2.0, 3, 6, "2", None):
            with self.assertRaises(ValueError):
                actions.upscale_size(self.size, wrong)
        for huge in ((2050, 2050), (4100, 500)):
            with self.assertRaises(ValueError):
                actions.upscale_size(huge, 4)

    def test_upscale_uses_original_file_and_no_diffusion_seed(self):
        with patch.object(actions, "upscale_ready", return_value=True):
            job, = self.request("/upscale", factor=4, width=33, seed=999)
            self.assertEqual(job["action"], "upscale")
            self.assertEqual(job["init_image"], self.file.name)
            self.assertEqual(job["meta"]["parent"], self.id)
            self.assertEqual(job["width"], 1612)
            self.assertEqual(job["upscale_mode"], "natural")
            self.assertEqual(job["engine"], "swinir")
            self.assertNotIn("seed", job)
        for model in (self.root / "missing", self.file):
            with patch.object(actions, "natural_model", return_value=model), self.assertRaisesRegex(ValueError, "SwinIR"):
                self.request("/upscale", factor=2)

    def test_upscale_routes_require_only_the_selected_weights(self):
        with patch.object(actions, "upscale_ready", side_effect=lambda f: f == 4):
            self.assertEqual(self.post("/upscale", image_id=self.id, factor=2)[0], 400)
            code, result = self.post("/upscale", image_id=self.id, factor=4, upscale_mode="natural")
            self.assertEqual(code, 200)
            self.assertEqual(result["item"]["engine"], "swinir")
            code, result = self.post("/upscale", image_id=self.id, factor=2, upscale_mode="creative", effort="fast")
        self.assertEqual(code, 200)
        item = result["item"]
        self.assertEqual((item["engine"], item["upscale_mode"], item["factor"]), ("ideogram4.6", "creative", 2))
        self.assertEqual(item["effort"], "fast")
        self.assertIn("seed", item)
        self.assertNotIn("prepare_instruction", [s["id"] for s in item["stages"]])
        for value in ("legacy", "typo", None, [], False):
            self.assertEqual(self.post("/upscale", image_id=self.id, factor=2, upscale_mode=value)[0], 400)
        with patch.object(engine46, "available", return_value=False), self.assertRaisesRegex(ValueError, "Ideogram"):
            self.request("/upscale", factor=2, upscale_mode="creative")

    def test_creative_render_keeps_requested_canvas_and_metadata(self):
        with patch.object(engine46, "available", return_value=True):
            settings, = self.request("/upscale", factor=2, upscale_mode="creative")
        job = dict(settings, id="e"*12, status="running", selection=None, requested_freedom="low")
        with patch.object(server, "OUTPUT_DIR", str(self.root)), patch.object(server, "jobs", {}), \
                patch.object(engine46, "generate", return_value=json.loads(actions.CREATIVE_UPSCALE)) as generate:
            result = server.render_job(job, Mock(), Mock(), Mock())
        call = generate.call_args.kwargs
        self.assertEqual((call["width"], call["height"], call["upscale_factor"]), (806, 1058, 2))
        self.assertEqual(call["init_image"], str(self.file))
        self.assertEqual((result["action"], result["upscale_mode"], result["factor"]), ("upscale", "creative", 2))
        self.assertFalse(actions.can_vary(dict(result, engine="ideogram4.6")))

    def test_creative_grid_and_output_limits(self):
        self.assertEqual(engine46.upscale_reference_size((672, 896), 2), (384, 512))
        self.assertEqual(engine46.upscale_reference_size((256, 512), 2), (256, 512))
        for grid in [(800, 1056), (4096, 4096), (512, 3072), (256, 256)]:
            w, h = engine46.upscale_reference_size(grid, 4)
            self.assertEqual((w % 32, h % 32), (0, 0))
            self.assertTrue(256 <= min(w, h) <= max(w, h) <= 1536)
        for size in [(1200, 1200), (1200, 150), (60, 60)]:
            actions.upscale_size(size, 4, "natural")
            with self.assertRaisesRegex(ValueError, "Creative"):
                actions.upscale_size(size, 4, "creative")

    def test_expand_exact_margin_crop_on_off_grid_result(self):
        m = dict(left=23, top=32, right=94, bottom=0)
        job, = self.request("/expand", margins=m, message="Distant mountains")
        self.assertEqual((job["width"], job["height"]), (520, 561))
        self.assertEqual(job["meta"]["parent"], self.id)
        self.assertIn("Distant mountains", job["instruction"])
        generated = Image.new("RGB", (512, 544), "blue")
        result = actions.finish_expansion(self.image, generated, m)
        self.assertEqual(result.size, (520, 561))
        self.assertIsNone(ImageChops.difference(self.image, result.crop((23, 32, 426, 561))).getbbox())
        self.assertEqual(result.getpixel((22, 300)), (0, 0, 255))
        self.assertEqual(result.getpixel((519, 400)), (0, 0, 255))

    def test_expand_rejects_empty_negative_missing_or_oversize_margins(self):
        zero = dict.fromkeys(actions.SIDES, 0)
        for bad in (None, {}, zero, dict(zero, left=1.5), dict(zero, left=True), dict(zero, top=-1),
                    dict(zero, bottom=8192), dict(zero, top=4000), dict(zero, left=4000, top=4000)):
            with self.assertRaises(ValueError):
                self.request("/expand", margins=bad)

    def test_expand_rectangle_keeps_only_selected_pixels(self):
        rect = dict(x=16, y=9, width=384, height=494)
        margins = dict(left=20, top=13, right=41, bottom=0)
        job, = self.request("/expand", selection=rect, margins=margins)
        self.assertEqual((job["width"], job["height"]), (445, 507))
        self.assertEqual(job["selection_bounds"], (16, 9, 400, 503))
        self.assertEqual(job["meta"]["message"], "Expand selection")
        self.assertEqual(job["meta"]["parent"], self.id)
        self.assertEqual(job["edit_method"], "expand")
        kept = actions.expansion_source(self.file, job["selection"])
        self.assertEqual(kept.size, (384, 494))
        self.assertEqual(kept.getpixel((8, 3)), (16, 33, 237))
        generated = Image.new("RGB", (416, 480), "blue")
        result = actions.finish_expansion(kept, generated, job["expansion"])
        self.assertEqual(result.size, (445, 507))
        self.assertIsNone(ImageChops.difference(kept, result.crop((20, 13, 404, 507))).getbbox())
        for xy in [(19, 13), (404, 13), (170, 12)]:
            self.assertEqual(result.getpixel(xy), (0, 0, 255))
        self.assertIsNone(ImageChops.difference(self.image, actions.expansion_source(self.file)).getbbox())

    def test_expand_queue_exposes_bounds_without_sharing_masks(self):
        code, result = self.post("/expand", image_id=self.id,
                                 selection=dict(x=15, y=0, width=388, height=529),
                                 margins=dict(left=15, right=50, top=0, bottom=1))
        self.assertEqual(code, 200)
        self.assertEqual(result["item"]["selection_bounds"], (15, 0, 403, 529))
        self.assertNotIn("selection", result["item"])
        self.assertEqual(result["item"]["width"], 453)

    def test_expand_rectangle_rejects_invalid_or_painted_input(self):
        margins = dict(left=160, top=0, right=100, bottom=0)
        valid = dict(x=0, y=0, width=300, height=300)
        for bad in [{}, [], {"mask": "paint"}, dict(valid, x=-1), dict(valid, width=404),
                    dict(valid, y=230), dict(valid, width=0), dict(valid, x=True),
                    dict(valid, width=300.5), dict(valid, extra=True)]:
            with self.subTest(selection=bad), self.assertRaises(ValueError):
                self.request("/expand", selection=bad, margins=margins)
        # The output size limit applies to the selected rectangle plus margins.
        with self.assertRaisesRegex(ValueError, "256"):
            self.request("/expand", selection=dict(valid, height=255), margins=margins)

    def test_batch_variations_share_caption_but_never_seed(self):
        with patch.object(actions.secrets, "randbits", side_effect=[14, 19, 19, 23, 31, 17]):
            jobs = self.request("/variations", count=4, seed=14, width=99, instruction="ignore")
        self.assertEqual({job["seed"] for job in jobs}, {19, 23, 31, 17})
        for job in jobs:
            self.assertEqual(json.loads(job["instruction"]), self.item["caption"])
            self.assertEqual(job["meta"]["variant_root"], self.id)
            self.assertEqual(job["meta"]["variation_of"], self.id)
            self.assertIsNone(job["meta"]["parent"])
            self.assertEqual(job["width"], 403)
            self.assertEqual(job["creative_freedom"], "low")
            self.assertNotIn("prepare_instruction", [s["id"] for s in job["stages"]])

    def test_single_variation_uses_the_exact_seed_and_saved_caption(self):
        for seed in (0, self.item["seed"], 234623407362418, 2**53 - 1):
            with self.subTest(seed=seed), patch.object(actions, "fresh_seed", side_effect=AssertionError):
                job, = self.request("/variations", seed=seed, instruction="ignore")
                self.assertEqual(job["seed"], seed)
                self.assertEqual(json.loads(job["instruction"]), self.item["caption"])
                self.assertEqual(job["meta"]["variation_of"], self.id)
                status, response = self.post("/variations", image_id=self.id, count=1, seed=seed)
                self.assertEqual(status, 200)
                self.assertEqual(response["item"]["seed"], seed)
                self.assertNotIn("items", response)

    def test_invalid_seed_never_substitutes_a_random_variation(self):
        for value in (None, True, -1, 1.5, "23", 2**53):
            with self.subTest(seed=value):
                status, result = self.post("/variations", image_id=self.id, count=1, seed=value)
                self.assertEqual(status, 400)
                self.assertIn("seed", result["error"])

    def test_branch_with_edit_or_expansion_inherits_through_selected_image(self):
        origin = "a" * 12
        later = "c" * 12
        server.library.save(self.root, dict(id=origin, action="chat", reply="An idea", meta=dict(parent=None)))
        self.save(meta=dict(parent=origin, message="A cup"))
        server.library.save(self.root, dict(id=later, action="chat", reply="Later", meta=dict(parent=self.id)))
        ref = "d" * 12 + ".png"
        self.image.save(self.root / ref)
        original = self.file.with_suffix(".json").read_bytes()
        rect = dict(x=16, y=9, width=384, height=494)
        for route, params in [
            ("/edit", dict(init_image=self.file.name, reference_images=[ref], instruction="Use image 2",
                           meta=dict(parent=later), seed=77)),
            ("/expand", dict(image_id=self.id, parent=later, message="Extend the table",
                             margins=dict(left=20, top=13, right=41, bottom=0))),
        ]:
            with self.subTest(route=route):
                code, result = self.post(route, branch_origin=origin, selection=rect, **params)
                self.assertEqual(code, 200, result)
                branch, job = result["items"]
                self.assertEqual(job, result["item"])
                self.assertEqual(job["meta"]["parent"], branch["id"])
                self.assertEqual(job["selection_bounds"], (16, 9, 400, 503))
                self.assertEqual(job["init_image"], self.file.name)
                self.assertEqual(branch["meta"], dict(parent=self.id, source=self.id, side="assistant", origin=origin))
                self.assertEqual(branch["canvas"], self.id)
                self.assertEqual([item["id"] for item in server.conversation.ancestors(self.root, branch["id"])],
                                 [branch["id"], self.id, origin])
                if route == "/edit":
                    self.assertEqual(job["meta"]["attachments"], [ref])
                    self.assertEqual(job["meta"]["first_number"], 2)
                    self.assertEqual(job["seed"], 77)
                else:
                    self.assertEqual(job["meta"]["message"], "Extend the table")
                    self.assertEqual((job["width"], job["height"]), (445, 507))
        self.assertEqual(self.file.with_suffix(".json").read_bytes(), original)
        self.assertEqual(len(list(self.root.glob("*.png"))), 2)

    def test_invalid_image_actions_do_not_create_branches(self):
        upload = "c" * 12 + ".png"
        self.image.save(self.root / upload)
        for route, params in [
            ("/edit", dict(instruction="Edit", init_image=self.file.name, selection={"mask": "bad"})),
            ("/edit", dict(instruction="Edit", init_image=upload)),
            ("/expand", dict(image_id=self.id, margins=dict(left=0, top=0, right=0, bottom=0))),
            ("/variations", dict(image_id=self.id, count=2)),
        ]:
            with self.subTest(route=route):
                self.assertEqual(self.post(route, branch_origin=self.id, **params)[0], 400)
        self.assertEqual(list(self.root.glob("*.json")), [self.file.with_suffix(".json")])

    def test_inherited_image_actions_stay_in_new_chat(self):
        code, result = self.post("/branch", source=self.id)
        self.assertEqual(code, 201)
        branch = result["item"]["id"]
        status, edit = self.post("/edit", instruction="Change the sky", init_image=self.file.name,
                                 meta={"parent": branch})
        self.assertEqual(status, 200)
        self.assertEqual(edit["item"]["meta"]["parent"], branch)
        self.assertEqual(edit["item"]["meta"]["attachments"], [])
        with patch.object(server, "OUTPUT_DIR", str(self.root)):
            replay = server.regeneration_request(self.id, "high", branch)
        expanded, = self.request("/expand", parent=branch, margins=dict(left=20, top=10, right=0, bottom=0))
        for job in [expanded, replay, *self.request("/variations", parent=branch)]:
            self.assertEqual(job["meta"]["parent"], branch)
            self.assertNotIn("variant_root", job["meta"])
        with patch.object(actions, "upscale_ready", return_value=True):
            copy, = self.request("/upscale", factor=2, parent=branch)
        self.assertEqual(copy["meta"]["parent"], branch)
        self.assertEqual(copy["init_image"], self.file.name)
        self.assertIsNone(self.request("/variations")[0]["meta"]["parent"])

    def test_upscale_from_older_image_appends_to_current_turn(self):
        reply = "c" * 12
        server.library.save(self.root, dict(id=reply, action="chat", meta={"parent": self.id}, reply="Looks good"))
        with patch.object(actions, "upscale_ready", return_value=True):
            code, result = self.post("/upscale", image_id=self.id, factor=2, parent=reply)
            self.assertEqual(code, 200)
            self.assertEqual(result["item"]["meta"]["parent"], reply)
            self.assertEqual(result["item"]["init_image"], self.file.name)
            for unknown in ("d" * 12, 12, [], "bad"):
                self.assertEqual(self.post("/upscale", image_id=self.id, factor=2, parent=unknown)[0], 400)

    def test_failed_previous_job_does_not_orphan_a_queued_upscale(self):
        earlier = "e" * 12
        prior = {"status": "running", "meta": {"parent": self.id}}
        session = Mock()
        session.request.return_value = {"model": "swinir"}
        with patch.multiple(server, OUTPUT_DIR=str(self.root), jobs={earlier: prior}, job_revision=0), \
                patch.object(actions, "upscale_ready", return_value=True):
            server.validate_parent(earlier)
            job, = self.request("/upscale", factor=2, parent=earlier)
            job.update(id="f" * 12, status="running")
            prior["status"] = "error"
            result = server.render_job(job, session, Mock(), Mock())
        self.assertEqual(job["meta"]["parent"], self.id)
        self.assertEqual(result["init_image"], self.file.name)

    def test_queue_contains_every_sibling_once(self):
        status, result = self.post("/variations", image_id=self.id, count=4)
        self.assertEqual(status, 200)
        self.assertEqual(len({job["id"] for job in result["items"]}), 4)
        self.assertEqual(result["item"], result["items"][0])
        self.assertTrue(all(job["status"] == "queued" for job in result["items"]))

    def test_edit_variations_reuse_original_source_reference_order_and_style(self):
        names = [letter*12 + ".png" for letter in "ade"]
        for name in names:
            self.image.save(self.root / name)
        meta = dict(message="Change the sky", parent="a"*12, style_reference=2)
        caption = {"high_level_instruction": "Match image 2."}
        self.save(action="edit", edit_method="edit", init_image=names[0], reference_images=names[1:],
                  instruction_caption=caption, caption=None, meta=meta, lora="sky.safetensors")
        with patch.object(engine46, "available_loras", return_value={"sky.safetensors": "sky"}):
            jobs = self.request("/variations", count=2)
        for job in jobs:
            self.assertEqual(job["init_image"], names[0])
            self.assertEqual(job["reference_images"], names[1:])
            self.assertEqual(job["meta"], dict(meta, variation_of=self.id))
            self.assertEqual(json.loads(job["instruction"]), {"instruction_caption": caption})
            self.assertEqual(job["lora"], "sky.safetensors")
        with patch.object(engine46, "available_loras", return_value={}):
            with self.assertRaisesRegex(ValueError, "LoRA"):
                self.request("/variations")

    def test_edit_and_references_keep_their_normal_resolution(self):
        with patch.object(engine46, "canvas", return_value=(896, 896)):
            for extras in ([], ["b"], ["b", "c"]):
                plan = engine46.reference_plan("a", extras, (672, 384))
                self.assertEqual(plan, [("a", (672, 384))] + [(name, (896, 896)) for name in extras])

    def test_seeded_variation_replays_the_caption_without_legacy_overrides(self):
        ref = "a"*12 + ".png"
        self.image.save(self.root / ref)
        caption = {"high_level_instruction": "An ink drawing."}
        for method in ("edit", "redraw"):
            self.save(action="edit", edit_method=method, init_image=ref, instruction_caption=caption, caption=None)
            session = Mock()
            session.request.return_value = dict(instruction_caption=caption)
            with patch.multiple(server, OUTPUT_DIR=self.root, jobs={}, job_queue=queue.Queue(), job_revision=0):
                server.enqueue(self.request("/variations", count=1, seed=42))
                job = server.jobs[server.job_queue.get_nowait()]
                result = server.render_job(job, session, Mock(), Mock())
            request = session.request.call_args.args[0]
            self.assertNotIn("redraw", request)
            self.assertEqual(result["edit_method"], "edit")
            self.assertEqual(request["seed"], 42)
            self.assertEqual(json.loads(request["prompt"])["instruction_caption"], caption)

    def test_variations_keep_the_saved_caption_and_references_without_legacy_overrides(self):
        ref = "a"*12 + ".png"
        self.image.save(self.root / ref)
        other = "b"*12 + ".png"
        self.image.save(self.root / other)
        caption = {"high_level_instruction": "Replace the subject with the one from image 2."}
        self.save(action="edit", edit_method="edit", init_image=ref, reference_images=[other],
                  instruction_caption=caption, caption=None, subject_replacement=True)
        for job in self.request("/variations", count=2):
            self.assertNotIn("subject_replacement", job)
            self.assertEqual(json.loads(job["instruction"]), {"instruction_caption": caption})
            self.assertEqual(job["reference_images"], [other])

    def test_preserve_every_constraint_in_a_prepared_edit(self):
        keep = [{"desc": "Same blue background."}, {"desc": "Keep the original face."},
                {"desc": "Keep the other person unchanged."}]
        change = "Replace the face of the person on the left."
        caption = {"high_level_instruction": change, "content_that_stay_the_same": keep}
        prompt = json.dumps({"instruction_caption": caption})
        session = Mock()
        engine46.generate(prompt=prompt, width=672, height=384, seed=42, output_path="out.png",
                          init_image="a.png", reference_images=["b.png"], session=session,
                          on_progress=Mock(), on_phase=Mock())
        session.request.assert_called_once()
        self.assertEqual(json.loads(session.request.call_args.args[0]["prompt"])["instruction_caption"], caption)

    def test_unsupported_variations_are_rejected(self):
        for count in (1, 3, 8, True, 2.0, "4"):
            with self.assertRaises(ValueError):
                self.request("/variations", count=count)
        for changes in (dict(edit_method="selection"), dict(edit_method="expand"),
                        dict(engine="realesrgan"), dict(caption=None),
                        dict(init_image="a"*12 + ".png", instruction_caption={"high_level_instruction": "Edit"})):
            self.save(**changes)
            with self.assertRaises(ValueError):
                self.request("/variations")

    def test_reject_untrusted_image_paths(self):
        for invalid in (None, 4, "../" + self.id, self.file.name, "a"*12):
            with self.assertRaises(ValueError):
                actions.source_image(self.root, invalid)


if __name__ == "__main__":
    unittest.main()
