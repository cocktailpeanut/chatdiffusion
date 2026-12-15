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
    def test_stages_keep_reference_and_layout_paths(self):
        def steps(prompt, editing=False, level=freedom.DEFAULT):
            return [s["id"] for s in engine46.render_stages(prompt, editing, level)]

        self.assertEqual(freedom.DEFAULT, "low")
        self.assertNotIn("load_adapter", steps("a house"))
        self.assertIn("prepare_instruction", steps("a house"))
        for level in ("medium", "high"):
            self.assertIn("load_adapter", steps("a house", level=level))
        for level in freedom.LEVELS:
            self.assertIn("load_adapter", steps("new roof", True, level))
            self.assertNotIn("prepare_instruction", steps('{"high_level_description":"house"}', level=level))
            self.assertNotIn("prepare_instruction", steps('{"instruction_caption":{}}', True, level))

    def test_numbered_choice_preserves_style_without_other_ideas(self):
        history = [["user", "Give me three ideas for a charcoal drawing."],
                   ["assistant", "Try these\n\n1. **Forest**\nMisty woods.\n\n2. A beach.\n\n3. A train.\n\n"
                                 "Use hard shadows.\n\nWant a prompt?"]]
        selected = freedom.selected_idea("#1", history)
        self.assertIn("charcoal", selected)
        self.assertIn("Misty woods", selected)
        self.assertIn("Use hard shadows", selected)
        self.assertNotIn("beach", selected)
        self.assertNotIn("train", selected)
        self.assertNotIn("Want a prompt?", freedom.selected_idea("Render 3.", history))
        self.assertIsNone(freedom.selected_idea("2 but at sunset", history))
        self.assertIsNone(freedom.selected_idea("7", history))
        self.assertIsNone(freedom.selected_idea("1", []))

    def test_quoted_idea_titles_and_list_items_stay_literal(self):
        history = [["user", "Suggest titles"], ["assistant", '1. "Day One"\n2. "Images 1 and 2"']]
        selected = freedom.selected_idea('Render the second idea with "image 7" below.', history)
        self.assertIn('"Images 1 and 2"', selected)
        self.assertNotIn("Day One", selected)

    def test_direct_protects_literal_text(self):
        ask = Mock(return_value="SCENE|A red sign\nBACKGROUND|Cream\nOBJECT|Small clock\n"
                                "LETTERING|OPEN|At the top\nLETTERING|Extra|Above it")
        description = json.loads(freedom.direct(ask, 'A sign reading "OPEN"', 512, 768, None))
        parts = description["compositional_deconstruction"]["elements"]
        self.assertEqual([p["text"] for p in parts if p["type"] == "text"], ["OPEN"])
        spoken = json.loads(freedom.direct(ask, 'A voice whispers “OPEN” behind a door.', 512, 768, None))
        self.assertFalse(any(e["type"] == "text" for e in spoken["compositional_deconstruction"]["elements"]))
        self.assertEqual(freedom.compact_description("A cat", "invalid reply", False),
                         {"high_level_description": "A cat"})

    def test_medium_calls_just_the_caption_pass(self):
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
        replay = server.regeneration_request(self.first["id"], "medium")
        self.assertEqual(replay["instruction"], "A blue bird.")
        self.assertEqual(replay["creative_freedom"], "medium")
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
