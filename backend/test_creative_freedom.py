"""Prompt preparation and replay tests that run without model weights or GPU access."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import conversation
import creative_freedom as freedom
import engine46
import server


class FreedomTests(unittest.TestCase):
    def test_mac_writer_reads_the_system_prompts_from_comfyui(self):
        import mlx_text
        node = Path(self.enterContext(tempfile.TemporaryDirectory())) / "nodes_ideogram4.py"
        node.write_text("import torch\nMAGIC_PROMPT_T2I_BRIEF = 'brief\\n'\nMAGIC_PROMPT_T2I_CAPTION = 'cap' 'tion'\n"
                        "MAGIC_PROMPT_EDIT = \"edit\"\ndef f():\n    MAGIC_PROMPT_EDIT = 'not this'\n", encoding="utf-8")
        ig = mlx_text.Ideogram(node)
        self.assertEqual((ig.MAGIC_PROMPT_T2I_BRIEF, ig.MAGIC_PROMPT_T2I_CAPTION, ig.MAGIC_PROMPT_EDIT),
                         ("brief\n", "caption", "edit"))
        node.write_text("MAGIC_PROMPT_T2I_BRIEF = 'brief'\n", encoding="utf-8")
        with self.assertRaisesRegex(RuntimeError, "MAGIC_PROMPT_T2I_CAPTION"):
            mlx_text.Ideogram(node)
        self.assertEqual(ig.magic_prompt_aspect_ratio(1366, 768), "683:384")
        self.assertEqual(ig.magic_prompt_aspect_ratio(4000, 500), "6:1")
        self.assertEqual(ig.extract_first_json_object('{bad {"b": [1, {"c": 2}]} tail}'), {"b": [1, {"c": 2}]})

    def test_every_written_prompt_loads_the_adapter(self):
        def steps(prompt, editing=False):
            return [s["id"] for s in engine46.render_stages(prompt, editing)]

        self.assertEqual((freedom.LEVELS, freedom.DEFAULT), (("low", "high"), "low"))
        for editing in (False, True):
            self.assertIn("load_adapter", steps("a house", editing))
            self.assertIn("prepare_instruction", steps("a house", editing))
        self.assertNotIn("prepare_instruction", steps('{"high_level_description":"house"}'))
        self.assertNotIn("prepare_instruction", steps('{"instruction_caption":{}}', True))

    def test_low_calls_just_the_caption_pass(self):
        from types import SimpleNamespace
        ig = SimpleNamespace(magic_prompt_aspect_ratio=lambda w, h: "4:3",
                             MAGIC_PROMPT_T2I_CAPTION="caption only", ELEMENT_KEYS=["type", "desc"],
                             extract_first_json_object=json.loads)
        writer = Mock()
        writer.decode.return_value = json.dumps({"aspect_ratio": "4:3", "high_level_description": "house",
            "compositional_deconstruction": {"elements": [{"type": "obj", "desc": "door", "bbox": [1,2,3,4]}]}})
        with patch.dict("sys.modules", {"comfy_extras": SimpleNamespace(nodes_ideogram4=ig)}):
            caption = json.loads(freedom.single_pass(writer, "Red door", 1024, 768, 55))
        writer.generate.assert_called_once()
        self.assertEqual(writer.generate.call_args.kwargs["seed"], 55)
        self.assertEqual(writer.tokenize.call_args.kwargs["system_prompt"], "caption only")
        self.assertIn("Red door", writer.tokenize.call_args.args[0])
        self.assertNotIn("aspect_ratio", caption)
        self.assertNotIn("bbox", caption["compositional_deconstruction"]["elements"][0])


class RegenerationTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        output = patch.object(server, "OUTPUT_DIR", self.root)
        output.start()
        self.addCleanup(output.stop)
        self.first = {"id": "a" * 12, "engine": "ideogram4.6", "image": "/image/" + "a"*12 + ".png",
                      "seed": 52, "width": 1024, "height": 768, "lora": "ink.safetensors",
                      "meta": {"message": "1", "parent": "b"*12, "render_prompt": "A blue bird."}}

    def write(self, row):
        (self.root / (row["id"] + ".json")).write_text(json.dumps(row), encoding="utf8")
        (self.root / (row["id"] + ".png")).touch()

    def test_reuse_prompt_settings_and_parent(self):
        self.write(self.first)
        replay = server.regeneration_request(self.first["id"], "high")
        self.assertEqual(replay["instruction"], "A blue bird.")
        self.assertEqual(replay["creative_freedom"], "high")
        for name in ("seed", "width", "height", "lora"):
            self.assertEqual(replay[name], self.first[name])
        self.assertEqual(replay["meta"]["message"], "1")
        self.assertEqual(replay["meta"]["parent"], "b"*12)
        self.assertNotIn("variant_root", replay["meta"])
        self.assertEqual(replay["meta"]["regenerated_from"], self.first["id"])
        self.assertNotIn("init_image", replay)

    def test_standalone_versions_have_a_shared_root_and_no_extra_context(self):
        self.first["meta"] = {"message": "A tree"}
        self.write(self.first)
        first_replay = server.regeneration_request(self.first["id"], "low")
        self.assertEqual(first_replay["instruction"], "A tree")
        second = dict(self.first, id="c"*12, meta=first_replay["meta"])
        self.write(second)
        again = server.regeneration_request(second["id"], "high")
        self.assertEqual(again["meta"]["variant_root"], self.first["id"])
        self.assertEqual(again["meta"]["regenerated_from"], second["id"])
        self.assertIsNone(again["meta"]["parent"])
        self.assertEqual(len(list(conversation.ancestors(self.root, second["id"]))), 1)

    def test_reject_ineligible_or_missing_sources(self):
        for fields in ({"action": "edit"}, {"edit_method": "compose"}, {"action":"chat"},
                       {"init_image": "d"*12 + ".png"}, {"reference_images": ["e"*12 + ".png"]},
                       {"meta": {"layout": {"elements": [1]}, "message": "Tree"}},
                       {"meta": {"message": '{"high_level_description":"a tree"}'}}, {"seed": None}):
            with self.subTest(fields=fields), self.assertRaises(ValueError):
                self.write(dict(self.first, **fields))
                server.regeneration_request(self.first["id"], "low")
        for bad_id in ("../bad", None, "9"*12):
            with self.assertRaises(ValueError):
                server.regeneration_request(bad_id, "low")


if __name__ == "__main__":
    unittest.main()
