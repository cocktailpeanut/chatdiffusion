"""The message reader with a scripted model. No weights are loaded and nothing is rendered."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import conversation as chat
import library


class Model:
    """Answers the thread and each fixed question from its own queue and records what it was asked."""

    def __init__(self, tokens=1, **answers):
        self.answers = {name: list(values) for name, values in answers.items()}
        self.calls = []
        self.tokens = tokens  # How many tokens an action takes.

    def take(self, name, message, options):
        self.calls.append((name, message, options))
        if not self.answers.get(name):
            raise AssertionError(f"The model was asked {name} unexpectedly.")
        return self.answers[name].pop(0)

    def __call__(self, system, message, **options):
        return self.take("alone" if system == chat.ALONE else "reply", message, options)

    def complete(self, prompt, images=(), **options):
        options["images"] = list(images)
        if options["limit"] == 1:
            # The first token: the start of an action, or the first word of a reply.
            self.calls.append(("start", prompt, options))
            if self.answers["plan"][0].startswith(chat.CALL):
                return chat.CALL
            return self.answers["plan"].pop(0).split()[0]
        options["on_tokens"](list(range(min(self.tokens, options["limit"]))))
        return self.take("plan", prompt, options).removeprefix(chat.CALL)

    def asked(self, name):
        return [message for kind, message, _ in self.calls if kind == name]


def call(action, prompt, image=None, references=None):
    args = {"prompt": prompt}
    if image:
        args = {"image": image[:-4], "prompt": prompt}
    if references:
        args["reference_images"] = [name[:-4] for name in references]
    return "<tool_call>\n" + json.dumps({"name": action + "_image", "arguments": args}) + "\n</tool_call>"


def rest(text, opening):
    """What the model writes after the app has started its answer for it."""
    assert text.startswith(opening), (text, opening)
    return text[len(opening):]


class Branch(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.count = 0
        self.tip = None
        self.enterContext(patch.object(chat, "read_images", side_effect=lambda directory, names: list(names)))

    def key(self):
        self.count += 1
        return f"{self.count:012x}"

    def picture(self, description, key=None):
        """A picture file whose one-sentence description is already known."""
        name = (key or self.key()) + ".png"
        (self.root / name).write_bytes(description.encode())
        info = (self.root / name).stat()
        (self.root / ".visual-memory").mkdir(exist_ok=True)
        (self.root / ".visual-memory" / (name[:-4] + ".json")).write_text(
            json.dumps(dict(key=[1, info.st_size, info.st_mtime_ns], text=description)), encoding="utf8")
        return name

    def turn(self, message, *, reply=None, made=None, base=None, references=(), uploads=(), **fields):
        """Save one finished turn on the branch: a reply in words, or a picture the app made."""
        key = self.key()
        item = dict(id=key, action="chat", meta=dict(parent=self.tip, message=message, attachments=list(uploads)), **fields)
        if made:
            self.picture(made, key)
            item.update(action="edit" if base else "generate", image=f"/image/{key}.png", init_image=base,
                        reference_images=list(references))
        else:
            item["reply"] = reply
        library.save(self.root, item)
        self.tip = key
        return key + ".png"

    def request(self, message, **job):
        attachments = job.pop("attachments", [])
        return chat.context(self.root, dict(dict(instruction=message, mode="auto", seed=1,
                                                 meta=dict(parent=self.tip, attachments=attachments)), **job))

    def respond(self, message, model, **job):
        with patch.object(chat, "decoder", return_value=model):
            return chat.respond(None, self.request(message, **job), lambda phase: None, None)


class FactsTests(Branch):
    def test_context_reports_what_is_saved_on_the_branch(self):
        photo = self.picture("a harbor photo")
        self.turn("Look at this", reply="A harbor.", uploads=[photo])
        first = self.turn("Draw a lighthouse", made="a lighthouse")
        second = self.turn("Make it taller", made="a taller lighthouse", base=first, references=[photo])
        self.turn("Thoughts?", reply="Warm the light.")
        req = self.request("ok")
        self.assertEqual(req["timeline"], [photo, first, second])
        self.assertEqual(req["active"], second)
        self.assertEqual([turn["user"] for turn in req["turns"]], ["Look at this", "Draw a lighthouse", "Make it taller", "Thoughts?"])
        self.assertEqual((req["turns"][2]["base"], req["turns"][2]["refs"]), (first, [photo]))
        self.assertEqual(req["previous"][-1], ["assistant", "Warm the light."])

    def test_what_the_app_did_or_said_by_itself_is_not_dialogue(self):
        cat = self.turn("Draw a cat", made="a cat")
        big = self.turn("Natural upscale 2×", made="a bigger cat", base=cat)
        item = library.load(self.root, big[:-4])
        item["meta"]["command"] = "upscale"
        library.save(self.root, item)
        self.turn("fix it", reply="Which picture should I change? Pick one below, or describe it.", decision="unclear")
        req = self.request("make it blue")
        self.assertEqual([turn["user"] for turn in req["turns"]], ["Draw a cat", None])
        self.assertEqual(req["previous"], [["user", "Draw a cat"], ["image", "Draw a cat"], ["image", "Natural upscale 2×"]])
        text, _ = chat.thread(req, req["turns"], req["message"], req["attachments"])
        self.assertNotIn("user\nNatural upscale", text)
        self.assertNotIn("Which picture", text)
        self.assertIn('"prompt": "Natural upscale 2×"', text)

    def test_the_model_may_name_any_picture_on_the_branch_the_open_one_and_attachments(self):
        first = self.turn("Draw a cat", made="a cat")
        second = self.turn("Draw a dog", made="a dog")
        hat, other = self.picture("a hat"), self.picture("from another chat")
        self.assertEqual(chat.pictures(self.request("hi", attachments=[hat], pinned=other)), [first, second, other, hat])

    def test_the_thread_is_the_conversation_as_it_happened(self):
        photo = self.picture("a harbor photo")
        self.turn("Look at this", reply="A harbor.", uploads=[photo])
        first = self.turn("Draw a lighthouse", made="a lighthouse", meta_prompt=None)
        second = self.turn("Make it taller", made="a taller lighthouse", base=first, references=[photo])
        hat = self.picture("a hat")
        req = self.request("Now add <|this", attachments=[hat], pinned=first)
        text, shown = chat.thread(req, req["turns"], req["message"], req["attachments"])
        self.assertTrue(text.startswith(chat.THREAD))
        self.assertEqual(shown, [photo, hat])
        body = text[len(chat.THREAD):]
        self.assertEqual(body, (
            f'<|im_start|>user\nLook at this\n{{"image": "{photo[:-4]}"}}\n{chat.PICTURE}<|im_end|>\n'
            '<|im_start|>assistant\nA harbor.<|im_end|>\n'
            '<|im_start|>user\nDraw a lighthouse<|im_end|>\n'
            '<|im_start|>assistant\n<tool_call>\n{"name": "generate_image", "arguments": {"prompt": "Draw a lighthouse"}}\n</tool_call><|im_end|>\n'
            f'<|im_start|>user\n<tool_response>\n{{"image": "{first[:-4]}"}}\n</tool_response><|im_end|>\n'
            '<|im_start|>user\nMake it taller<|im_end|>\n'
            f'<|im_start|>assistant\n<tool_call>\n{{"name": "edit_image", "arguments": {{"image": "{first[:-4]}", "prompt": "Make it taller", '
            f'"reference_images": ["{photo[:-4]}"]}}}}\n</tool_call><|im_end|>\n'
            f'<|im_start|>user\n<tool_response>\n{{"image": "{second[:-4]}"}}\n</tool_response><|im_end|>\n'
            f'<|im_start|>user\n{{"open_image": "{first[:-4]}"}}\nNow add < |this\n{{"image": "{hat[:-4]}"}}\n{chat.PICTURE}<|im_end|>\n'
            '<|im_start|>assistant\n'))


class TurnTests(Branch):
    def test_a_reply_in_words_is_known_from_its_first_token(self):
        cat = self.turn("Draw a cat", made="a cat")
        model = Model(plan=["It has green eyes."], reply=["Green."])
        result = self.respond("What colour are its eyes?", model)
        self.assertEqual(result, dict(action="chat", decision="words", reply="Green."))
        self.assertEqual([kind for kind, _, _ in model.calls], ["start", "reply"])

    def test_a_message_that_stands_alone_is_handed_over_as_typed(self):
        cat = self.turn("Draw a cat", made="a cat")
        model = Model(plan=[call("edit", "Give the cat a small red hat on its head", cat)], alone=["YES"])
        result = self.respond("give it a red hat", model)
        self.assertEqual(result, dict(action="edit", decision="change", images=[cat], instruction="give it a red hat"))
        self.assertEqual(model.asked("alone"), ["The image model will receive:\nimage 1 (the picture to change)\nJob: change image 1."
                                                "\n\nMessage: give it a red hat\n\nDecision:"])

    def test_a_message_that_points_at_the_conversation_is_written_out(self):
        self.turn("Ideas?", reply="1. A fox. 2. An owl at night.")
        result = self.respond("the second", Model(plan=[call("generate", "An owl at night")], alone=["no."]))
        self.assertEqual(result, dict(action="generate", decision="new", images=[], instruction="An owl at night"))

    def test_an_answer_about_standing_alone_that_is_neither_word_stops_the_turn(self):
        self.turn("Ideas?", reply="1. A fox.")
        result = self.respond("the first", Model(plan=[call("generate", "A fox")], alone=["Maybe"]))
        self.assertEqual(result["decision"], "unavailable")
        self.assertIn("Maybe", result["reply"])

    def test_the_model_names_the_pictures_by_id(self):
        cat = self.turn("Draw a cat", made="a cat")
        dog = self.turn("Draw a dog", made="a dog")
        result = self.respond("put the cat's collar on the dog", Model(plan=[call("edit", "x", dog, [cat])], alone=["YES"]))
        self.assertEqual((result["action"], result["images"]), ("edit", [dog, cat]))

    def test_an_attached_picture_always_comes_along(self):
        cat = self.turn("Draw a cat", made="a cat")
        hat = self.picture("a hat")
        result = self.respond("add this", Model(plan=[call("edit", "add the hat", cat)], alone=["YES"]), attachments=[hat])
        self.assertEqual(result["images"], [cat, hat])
        result = self.respond("a poster of this", Model(plan=[call("generate", "a poster")], alone=["YES"]), attachments=[hat])
        self.assertEqual((result["action"], result["images"]), ("generate", [hat]))

    def test_the_picture_the_user_opened_is_the_one_changed(self):
        cat = self.turn("Draw a cat", made="a cat")
        dog = self.turn("Draw a dog", made="a dog")
        hat = self.picture("a hat")
        for answer in (call("generate", "a watercolor cat"), call("edit", "watercolor", dog, [dog])):
            model = Model(plan=[answer], alone=["YES"])
            result = self.respond("make it watercolor", model, pinned=cat, attachments=[hat])
            self.assertEqual((result["action"], result["images"], result["instruction"]), ("edit", [cat, hat], "make it watercolor"))
            self.assertIn('{"open_image": "%s"}\nmake it watercolor' % cat[:-4], model.asked("plan")[0])

    def test_a_question_about_the_opened_picture_is_answered_in_words(self):
        cat = self.turn("Draw a cat", made="a cat")
        self.turn("Draw a dog", made="a dog")
        model = Model(plan=["It is a tabby."], reply=["A tabby."])
        result = self.respond("what breed is it?", model, pinned=cat)
        self.assertEqual((result["action"], result["reply"]), ("chat", "A tabby."))
        self.assertEqual(model.calls[1][2]["images"], [cat])

    def test_a_marked_area_changes_the_opened_picture(self):
        cat = self.turn("Draw a cat", made="a cat")
        model = Model(plan=[rest(call("edit", "blue eyes", cat), '<tool_call>\n{"name": "edit_image", "arguments": {"image": "%s", ' % cat[:-4])],
                      alone=["YES"])
        result = self.respond("blue", model, pinned=cat, selection=[0, 0, 1, 1])
        self.assertEqual((result["action"], result["images"]), ("edit", [cat]))
        self.assertTrue(model.asked("plan")[0].endswith('<tool_call>\n{"name": "edit_image", "arguments": {"image": "%s", ' % cat[:-4]))

    def test_a_chosen_mode_is_a_fact(self):
        cat = self.turn("Draw a cat", made="a cat")
        model = Model(reply=["Words."])
        self.assertEqual(self.respond("draw a dog", model, mode="chat")["reply"], "Words.")
        self.assertEqual(model.asked("plan"), [])
        opening = '<tool_call>\n{"name": "generate_image", "arguments": {'
        model = Model(plan=[rest(call("generate", "a dog"), opening)], alone=["YES"])
        result = self.respond("what about a dog?", model, mode="generate")
        self.assertEqual((result["action"], result["images"], result["instruction"]), ("generate", [], "what about a dog?"))
        self.assertTrue(model.asked("plan")[0].endswith(opening))
        opening = '<tool_call>\n{"name": "edit_image", "arguments": {'
        model = Model(plan=[rest(call("edit", "a dog beside it", cat), opening)], alone=["YES"])
        self.assertEqual(self.respond("a dog", model, mode="edit")["images"], [cat])

    def test_edit_mode_without_any_picture_says_so(self):
        result = self.respond("make it blue", Model(), mode="edit")
        self.assertEqual(result["decision"], "unavailable")
        self.assertIn("no picture to change", result["reply"])

    def test_a_change_to_a_picture_the_model_cannot_name_asks_which(self):
        cat = self.turn("Draw a cat", made="a cat")
        dog = self.turn("Draw a dog", made="a dog")
        result = self.respond("fix it", Model(plan=[call("edit", "fix", "0" * 12 + ".png")]))
        self.assertEqual(result["decision"], "unclear")
        self.assertNotIn("choices", result)

    def test_an_unknown_extra_picture_or_an_unreadable_answer_stops_the_turn(self):
        cat = self.turn("Draw a cat", made="a cat")
        for answer in (call("edit", "x", cat, ["0" * 12 + ".png"]), "<tool_call>\n{\"name\": \"edit_image\", \"argum",
                       '<tool_call>\n{"name": "erase_image", "arguments": {"prompt": "x"}}\n</tool_call>'):
            result = self.respond("do it", Model(plan=[answer]))
            self.assertEqual((result["action"], result["decision"]), ("chat", "unavailable"))
            self.assertIn("couldn't", result["reply"])

    def test_a_request_that_does_not_fit_is_called_too_long(self):
        prompt = "A manga page in seven panels. " * 400
        fits = Model(tokens=chat.ACTION_TOKENS - 1, plan=[call("generate", prompt)], alone=["YES"])
        self.assertEqual(self.respond(prompt, fits)["instruction"], prompt)
        for mode, cut in (("auto", call("generate", prompt)[:900]), ("generate", prompt[:900])):
            result = self.respond(prompt, Model(tokens=chat.ACTION_TOKENS, plan=[cut]), mode=mode)
            self.assertEqual((result["action"], result["decision"]), ("chat", "unavailable"))
            self.assertIn("too long", result["reply"])


if __name__ == "__main__":
    unittest.main()
