"""Conversation behavior without loading the model or the user's library."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import conversation as chat
import server


class ConversationTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)

    def save(self, key, parent=None, message="hi", extra_meta=None, **fields):
        if "reply" in fields:
            fields["action"] = "chat"
        else:
            fields["image"] = f"/image/{key}.png"
            (self.root / (key + ".png")).touch()
        data = dict(id=key, meta=dict(parent=parent, message=message, **(extra_meta or {})), **fields)
        (self.root / (key + ".json")).write_text(json.dumps(data), encoding="utf8")

    def save_reply(self, key, parent, message, result, **meta):
        for field in ("proposal", "offer_refs", "focus_refs"):
            if field in result:
                meta[field] = result[field]
        self.save(key, parent, message, extra_meta=meta, reply=result["reply"], offer=result.get("offer"))

    def request(self, message, parent=None, attachments=None, mode="auto", accept_offer=False):
        return chat.context(self.root, dict(meta=dict(parent=parent, attachments=attachments or []),
                                            mode=mode, seed=50, instruction=message, accept_offer=accept_offer))

    def run_model(self, request, *answers):
        ask = Mock(side_effect=answers)
        with patch.object(chat, "decoder", return_value=ask), patch.object(chat, "read_images", return_value=[]):
            result = chat.respond(None, request, Mock(), Mock())
        return result, ask

    def branch(self, source, side="assistant"):
        with patch.multiple(server, OUTPUT_DIR=str(self.root), jobs={}, job_revision=0, job_queue=Mock()):
            item = server.create_branch(dict(source=source, side=side))["item"]
            server.job_queue.put.assert_not_called()
            self.assertEqual(server.jobs[item["id"]]["revision"], 1)
        self.assertEqual(json.loads((self.root / (item["id"] + ".json")).read_text()), item)
        return item["id"]

    def test_branch_links_only_the_selected_history(self):
        first, later, followup = (c * 12 for c in "abc")
        self.save(first, message="Ideas?", reply="1. Harbor\n2. Forest", offer="generate")
        self.save(later, first, message="Try the harbor", reply="A lighthouse.")
        original = self.request("Go on", later)
        before = {path: path.read_bytes() for path in self.root.iterdir()}
        branch = self.branch(first)
        self.assertEqual(self.request("Generate it.", branch), self.request("Generate it.", first))
        self.save(followup, branch, message="Try the forest", reply="A treehouse.")
        nested = self.branch(followup)
        self.assertEqual(self.request("Go on", nested)["previous"], [
            ["user", "Ideas?"], ["assistant", "1. Harbor\n2. Forest"],
            ["user", "Try the forest"], ["assistant", "A treehouse."]])
        self.assertEqual(self.request("Go on", later), original)
        for path, data in before.items():
            self.assertEqual(path.read_bytes(), data)

    def test_branch_preserves_image_numbers_choices_and_active_canvas(self):
        upload, image, question = (c * 12 for c in "abc")
        filename = upload + ".png"
        (self.root / filename).touch()
        self.save(image, extra_meta={"attachments": [filename]})
        self.save(question, image, reply="Which one?", choices=[filename, image + ".png"])
        before = set(self.root.glob("*.png"))
        for source in (image, question):
            self.assertEqual(self.request("2", self.branch(source)), self.request("2", source))
        self.assertEqual(set(self.root.glob("*.png")), before)

    def test_revising_prompt_omits_its_answer_and_can_start_empty(self):
        first, later = "a" * 12, "b" * 12
        self.save(first, message="Ideas?", reply="Harbor or forest")
        self.save(later, first, message="Harbor")
        self.assertEqual(self.request("Forest", self.branch(later, "user")), self.request("Forest", first))
        self.assertEqual(self.request("Start over", self.branch(first, "user")), self.request("Start over"))

    def test_branch_rejects_unknown_or_unfinished_sources(self):
        first = "a" * 12
        self.save(first, reply="Hello")
        marker = self.branch(first)
        for source in (None, "../parent", "b" * 12, marker):
            with self.assertRaises(ValueError):
                self.branch(source)
        with self.assertRaises(ValueError):
            self.branch(first, "unknown")
        self.save(first, reply="")
        with self.assertRaises(ValueError):
            self.branch(first)

    def test_one_token_decision_before_vision(self):
        key = "a" * 12
        self.save(key)
        for message, digit, intent in [
            ("Give me three scary Tokyo ideas", "7", "ideas"),
            ("What would you improve about this?", "9", "critique"),
            ("Generate a prompt for #2", "6", "prompt"),
            ("Give me an image prompt that puts the dog on the couch.", "6", "prompt"),
            ("What should I type to remove the boat?", "4", "recommend"),
            ("Don't actually edit it. Just explain.", "5", "followup"),
            ("Do not actually render this yet", "0", "chat"),
            ("What would you change about this shot?", "3", "inspect"),
        ]:
            with self.subTest(message=message):
                ask = Mock(return_value=digit)
                self.assertEqual(chat.route(self.request(message, key), ask), intent)
                ask.assert_called_once()
                self.assertEqual(ask.call_args.args[0], chat.DISCUSSION_ROUTE)
                self.assertEqual(ask.call_args.kwargs, {"limit": 1})
                data = json.loads(ask.call_args.args[1].splitlines()[0])
                self.assertEqual(data["latest_user_message"], message)
                self.assertTrue(data["has_image"])

    def test_manual_modes_and_invalid_decisions(self):
        image = "c" * 12 + ".png"
        request = self.request("What colors are visible?", attachments=[image])
        ask = Mock(return_value="0")
        self.assertEqual(chat.route(request, ask), "chat")
        self.assertNotIn("images", ask.call_args.kwargs)
        self.assertNotIn(image, ask.call_args.args[1])
        for mode in ("generate", "edit"):
            request["mode"] = mode
            self.assertEqual(chat.route(request, ask), mode)
        ask.assert_called_once()
        for code in ("1", "2", "8"):
            req = self.request("Draw a scene", mode="chat")
            self.assertEqual(chat.route(req, Mock(return_value=code)), "chat")
        for code in ("", "12", "generate", "1 - create", "8"):
            with self.subTest(code=code):
                result, _ = self.run_model(self.request("Draw a scene"), code, "Can you clarify?")
                self.assertEqual(result["action"], "chat")
                self.assertNotIn("offer", result)

    def test_planning_model_only_writes_words(self):
        writer = Mock(return_value="Two ideas for the poster.")
        ask = Mock(side_effect=["7", "1"])
        with patch.object(chat, "decoder", return_value=ask):
            result = chat.respond(None, self.request("Brainstorm a poster"), Mock(), Mock(), writer=writer)
            self.assertEqual(result["engine"], "qwen3-vl-thinking")
            writer.assert_called_once()
            self.assertEqual(chat.respond(None, self.request("Paint a cat"), Mock(), Mock(),
                                          writer=writer)["action"], "generate")
            writer.assert_called_once()

    def test_followup_uses_full_reply_and_preserves_edit_target(self):
        photo, review, plan = (c * 12 for c in "abc")
        self.save(photo, message="A car in the rain")
        first = "How can we make this image look like a real photo?"
        critique = "1. Reduce glare.\n2. Add road texture.\n" + "More details. " * 290
        self.save(review, photo, first, reply=critique)
        question = "OK so how would you do it?"
        reply = "I'd tone down glare. I'd add wear to the pavement."
        for mode in ("auto", "chat"):
            req = self.request(question, review, mode=mode)
            with self.subTest(mode=mode), patch.object(chat, "read_images") as load:
                ask = Mock(side_effect=["4", reply, "1"])
                with patch.object(chat, "decoder", return_value=ask):
                    result = chat.respond(None, req, Mock(), Mock())
                load.assert_not_called()
                decision, answer, check = ask.call_args_list
                self.assertEqual(check.args[0], chat.reply_actions.CHECKS["edit"])
                self.assertEqual(check.kwargs, {"limit": 1})
                self.assertEqual(json.loads(check.args[1])["reply"], reply)
                self.assertEqual(decision.args[0], chat.DISCUSSION_ROUTE)
                self.assertNotIn("images", decision.kwargs)
                record = json.loads(decision.args[1].splitlines()[0])
                self.assertEqual(record["previous"][-1], ["assistant", critique])
                self.assertEqual(record["latest_user_message"], question)
                self.assertEqual(answer.kwargs["history"][-2:], [["user", first], ["assistant", critique]])
                self.assertTrue(answer.args[1].startswith(question))
                self.assertIn(chat.GUIDANCE["recommend"], answer.args[1])
                self.assertEqual(result, dict(action="chat", decision="recommend", reply=reply,
                                              offer="edit", proposal=reply,
                                              offer_refs=dict(files=[photo + ".png"], labels=[1])))
        self.save_reply(plan, review, question, result)
        accepted, ask = self.run_model(self.request("OK, do it.", plan), "8")
        self.assertEqual(accepted["action"], "edit")
        self.assertEqual(accepted["images"], [photo + ".png"])
        self.assertIn(reply, accepted["instruction"])
        self.assertNotIn("More details", accepted["instruction"])
        ask.assert_called_once()

    def test_vision_is_decided_per_question_without_losing_the_image(self):
        photo, review = "a"*12, "b"*12
        self.save(photo)
        self.save(review, photo, "Critique this photo.", reply="The lighting looks fake.")
        for question, code, visual, guidance in [
            ("Which of those is most important?", "5", False, "followup"),
            ("Why do you think the lighting looks fake?", "3", True, "inspect"),
            ("Give me other ideas for my next picture.", "7", False, "ideas"),
            ("Summarize that into a prompt.", "6", False, "prompt"),
            ("What's the capital of Portugal?", "0", False, None),
            ("How can I fix the street?", "9", True, "critique"),
            ("What do you think of this?", "unexpected", True, "inspect"),
        ]:
            with self.subTest(question=question):
                has_action_check = code not in ("7", "0")
                ask = Mock(side_effect=[code, "answer", "0"])
                with patch.object(chat, "decoder", return_value=ask), patch.object(
                        chat, "read_images", return_value=["pixels"]) as read:
                    result = chat.respond(None, self.request(question, review), Mock(), Mock())
                self.assertEqual(result["action"], "chat")
                self.assertEqual(ask.call_count, 3 if has_action_check else 2)
                self.assertNotIn("images", ask.call_args_list[0].kwargs)
                if guidance:
                    self.assertIn(chat.GUIDANCE[guidance], ask.call_args_list[1].args[1])
                if visual:
                    read.assert_called_once_with(str(self.root), [photo + ".png"])
                    self.assertEqual(ask.call_args_list[1].kwargs["images"], ["pixels"])
                else:
                    read.assert_not_called()
                    self.assertEqual(ask.call_args_list[1].kwargs["images"], [])
        self.save("c"*12, review, "What is 2+2?", reply="4")
        result, _ = self.run_model(self.request("Dim the lights.", "c"*12), "2")
        self.assertEqual(result["images"], [photo + ".png"])

    def test_specific_picture_and_exact_proposal_survive_summary_and_explanation(self):
        older, current, review, summary = (c*12 for c in "abcd")
        self.save(older)
        self.save(current, older)
        question = "What would you improve in the first picture?"
        proposal = "Soften the shadows. Preserve the rim light."
        ask = Mock(side_effect=["9", proposal, "1"])
        with patch.object(chat, "decoder", return_value=ask), patch.object(
                chat, "read_images", return_value=["pixels"]) as read:
            result = chat.respond(None, self.request(question, current), Mock(), Mock())
        read.assert_called_once_with(str(self.root), [older + ".png"])
        self.assertEqual(result["offer"], "edit")
        self.save_reply(review, current, question, result)
        parent = review
        for key, message, reply in [
            (summary, "Summarize it.", "Lift shadows slightly."),
            ("e" * 12, "Why would that work?", "This would reduce contrast."),
        ]:
            answer, ask = self.run_model(self.request(message, parent), "5", reply, "1")
            self.assertIn(proposal, ask.call_args.args[1])
            self.assertIn(reply, ask.call_args.args[1])
            self.assertEqual(answer["offer_refs"], dict(files=[older + ".png"], labels=[1]))
            self.assertEqual(answer["proposal"], proposal)
            self.assertEqual(answer["reply"], reply)
            self.save_reply(key, parent, message, answer)
            parent = key
        plan, ask = self.run_model(self.request("Apply that.", parent), "8")
        ask.assert_called_once()
        self.assertEqual(plan["action"], "edit")
        self.assertEqual(plan["images"], [older + ".png"])
        self.assertTrue(plan["instruction"].endswith(proposal))
        self.assertNotIn(answer["reply"], plan["instruction"])

    def review_older_image(self):
        older, current, review = (c * 12 for c in "abc")
        self.save(older)
        self.save(current, older)
        question = "What would you improve in the first picture?"
        answer, _ = self.run_model(self.request(question, current), "9", "Warm the light. Darken the sky.", "1")
        self.save_reply(review, current, question, answer)
        return older, current, review

    def test_discussion_keeps_its_subject_before_there_is_an_offer(self):
        older, current, review, explanation, proposal = (c * 12 for c in "abcde")
        self.save(older)
        self.save(current, older)
        for alternatives in ("Crop tightly or zoom out.", "1. Crop tightly.\n2. Zoom out."):
            question = "Critique the first photo. Give two alternatives."
            result, _ = self.run_model(self.request(question, current), "9", alternatives, "0")
            self.assertNotIn("offer", result)
            self.assertEqual(result["focus_refs"]["files"], [older + ".png"])
            self.save_reply(review, current, question, result)
            link = self.branch(review)
            discussion, _ = self.run_model(self.request("What is the trade-off?", link),
                                           "5", "It depends on the framing.", "0")
            self.save_reply(explanation, link, "What is the trade-off?", discussion)
            for code in ("4", "5"):
                request = self.request("Which would you choose?", explanation)
                self.assertEqual(request["active"], current + ".png")
                answer, _ = self.run_model(request, code, "Crop tightly.", "1")
                self.save_reply(proposal, explanation, request["message"], answer)
                applied, _ = self.run_model(self.request("Apply", proposal, mode="edit", accept_offer=True))
                self.assertEqual(applied["images"], [older + ".png"])
            edit, _ = self.run_model(self.request("Crop it.", review), "2")
            self.assertEqual(edit["images"], [older + ".png"])
            other, _ = self.run_model(self.request("Crop the second photo.", review), "2")
            self.assertEqual(other["images"], [current + ".png"])
        (self.root / (older + ".png")).unlink()
        missing, _ = self.run_model(self.request("Which would you choose?", review), "4", "Crop tightly.")
        self.assertNotIn("offer", missing)
        self.save_reply(explanation, review, "Which would you choose?", missing)
        blocked, _ = self.run_model(self.request("Crop it.", explanation), "2")
        self.assertIn("missing", blocked["reply"])

    def test_new_critique_targets_the_picture_actually_inspected(self):
        _, current, review = self.review_older_image()
        message = "What would you improve about this shot?"
        ask = Mock(side_effect=["9", "Remove the glare.", "1"])
        with patch.object(chat, "decoder", return_value=ask), patch.object(
                chat, "read_images", return_value=["pixels"]) as read:
            result = chat.respond(None, self.request(message, review), Mock(), Mock())
        read.assert_called_once_with(str(self.root), [current + ".png"])
        self.assertEqual(result["offer_refs"]["files"], [current + ".png"])
        self.save_reply("d" * 12, review, message, result)
        plan, _ = self.run_model(self.request("Apply that.", "d" * 12), "8")
        self.assertEqual(plan["images"], [current + ".png"])
        self.assertIn("Remove the glare.", plan["instruction"])

    def test_modified_edit_preserves_proposed_target_until_explicitly_redirected(self):
        older, current, review = self.review_older_image()
        message = "Just the light, leave the sky alone."
        plan, _ = self.run_model(self.request(message, review), "2", "Warm only the light.")
        self.assertEqual(plan["action"], "edit")
        self.assertEqual(plan["images"], [older + ".png"])
        self.assertIn("light", plan["instruction"])
        self.assertNotIn("Darken the sky.", plan["instruction"])
        explicit, _ = self.run_model(self.request("Warm the light in the second picture.", review), "2")
        self.assertEqual(explicit["images"], [current + ".png"])

    def test_rating_an_image_and_attaching_a_new_one_force_inspection(self):
        photo, review = "a"*12, "b"*12
        self.save(photo)
        self.save(review, photo, "How does it look?", reply="A little dark.")
        upload = "d"*12 + ".png"
        (self.root / upload).touch()
        cases = [
            ("How would you rate this photo from 1 to 10?", [], ["3", "7", "0"], [photo + ".png"]),
            ("Is this a possible solution?", [upload], ["0", "Yes"], [photo + ".png", upload]),
        ]
        for message, uploads, answers, expected in cases:
            with self.subTest(question=message):
                ask = Mock(side_effect=answers)
                with patch.object(chat, "decoder", return_value=ask), patch.object(
                        chat, "read_images", return_value=expected) as read:
                    result = chat.respond(None, self.request(message, review, uploads), Mock(), Mock())
                read.assert_called_once_with(str(self.root), expected)
                self.assertEqual(ask.call_args_list[1].kwargs["images"], expected)
                self.assertEqual(result["action"], "chat")

    def test_summary_as_prompt_keeps_edit_and_respects_chat_mode(self):
        photo, review = "a"*12, "b"*12
        self.save(photo)
        self.save(review, photo, "Give me feedback.", reply="Reduce the glare.", offer="edit")
        req = self.request("Summarize those suggestions into an edit prompt.", review)
        result, ask = self.run_model(req, "6", "Soften the glare on the car.", "1")
        self.assertEqual(result["offer"], "edit")
        self.assertEqual(result["proposal"], "Soften the glare on the car.")
        self.assertIn(chat.GUIDANCE["prompt"], ask.call_args_list[1].args[1])
        self.assertEqual(ask.call_args_list[1].kwargs["images"], [])
        result, _ = self.run_model(self.request("Change the color.", review, mode="chat"), "2", "Try blue.", "1")
        self.assertEqual(result["action"], "chat")

    def test_auto_renders_the_proposed_prompt_without_another_text_reply(self):
        key = "a" * 12
        proposal = "A small bookshop at dusk in watercolor."
        self.save(key, message="Write a prompt.", reply=proposal, offer="generate")
        for message in ["Generate it", "generate image", "Could you render it, please?",
                        "Generate a new image from this prompt", "Use that prompt to make an image",
                        "Create a picture based on the prompt above.", "Render using the previous prompt"]:
            with self.subTest(message=message):
                result, ask = self.run_model(self.request(message, key), "8")
                self.assertEqual(result, dict(action="generate", decision="accept", instruction=proposal, images=[]))
                ask.assert_called_once()
                data = json.loads(ask.call_args.args[1].splitlines()[0])
                self.assertEqual(data["pending_proposal"], "generate")
        for message in ["Generate an image prompt", "Create a prompt for the image",
                        "Generate a better image prompt from this prompt", "Rewrite that as a prompt"]:
            result, _ = self.run_model(self.request(message, key), "6", "A bookshop at dawn.", "1")
            self.assertEqual(result["action"], "chat")
            self.assertEqual(result["proposal"], "A bookshop at dawn.")
        declined, _ = self.run_model(self.request("Don't generate it yet", key), "0", "Okay.")
        self.assertNotIn("offer", declined)
        self.assertEqual(chat.route(self.request("Generate it", key, mode="chat"), Mock(return_value="8")), "chat")

    def test_offer_button_uses_exact_saved_proposal_without_classification(self):
        photo, turn = "a" * 12, "b" * 12
        self.save(photo)
        proposal = "Reduce glare on the water. Keep all the birds."
        self.save(turn, photo, reply="This keeps the reflection clear.", offer="edit",
                  extra_meta=dict(proposal=proposal, offer_refs=dict(files=[photo + ".png"], labels=[1])))
        req = self.request("Apply", turn, mode="edit", accept_offer=True)
        result, ask = self.run_model(req)
        ask.assert_not_called()
        self.assertEqual(result["decision"], "accept")
        self.assertEqual(result["action"], "edit")
        self.assertEqual(result["images"], [photo + ".png"])
        self.assertTrue(result["instruction"].endswith(proposal))

        for changed in (dict(mode="generate"), dict(attachments=["d" * 12 + ".png"]),
                        dict(pinned="e" * 12 + ".png"), dict(proposal=None)):
            with self.subTest(changed=changed), self.assertRaises(ValueError):
                self.run_model({**req, **changed})

    def test_action_check_can_reject_a_reply_without_losing_it(self):
        key = "a" * 12
        self.save(key)
        for decision, text, check in [
            ("9", "It works as is. I would leave it alone.", "0"),
            ("4", "Crop it tightly or show the entire landscape.", "0"),
            ("6", "What style do you prefer?", "0"),
            ("3", "A snowy street.", "not sure"),
            ("9", "Lift the shadows.", "1. Yes"),
            ("9", "Lift the shadows.", ""),
        ]:
            with self.subTest(decision=decision, text=text, check=check):
                ask = Mock(side_effect=[decision, text, check])
                stream = Mock()
                with patch.object(chat, "decoder", return_value=ask), patch.object(chat, "read_images", return_value=[]):
                    result = chat.respond(None, self.request("Thoughts?", key), Mock(), stream)
                self.assertEqual(result["action"], "chat")
                self.assertEqual(result["reply"], text)
                self.assertNotIn("offer", result)
                self.assertNotIn("proposal", result)
                self.assertEqual(ask.call_args.kwargs, {"limit": 1})
                stream.assert_called_once_with(text)

    def test_action_is_based_on_reply_and_respects_context(self):
        photo, parent = "a" * 12, "b" * 12
        self.save(photo)
        self.save(parent, photo, reply="Warm the light.", offer="edit")
        result, _ = self.run_model(self.request("Why?", parent), "5", "On reflection I would leave it alone.", "0")
        self.assertNotIn("offer", result)
        result, _ = self.run_model(self.request("How does this look?", photo), "3", "I would remove the cable.", "1")
        self.assertEqual(result["offer"], "edit")
        self.assertEqual(result["offer_refs"]["files"], [photo + ".png"])
        result, ask = self.run_model(self.request("Any feedback?"), "9", "Upload a photo.")
        self.assertEqual(ask.call_count, 2)
        self.assertNotIn("offer", result)

    def test_new_upload_or_pin_prevents_implicit_approval(self):
        turn = "a" * 12
        image = "b" * 12 + ".png"
        self.save(turn, reply="A soft watercolor.", offer="generate")
        for changed in (dict(attachments=[image]), dict(pinned=image)):
            req = {**self.request("Do it.", turn), **changed}
            result, ask = self.run_model(req, "8", "Which picture?")
            self.assertEqual(result["action"], "chat")
            data = json.loads(ask.call_args_list[0].args[1].splitlines()[0])
            self.assertNotIn("pending_proposal", data)

    def test_supplied_prompt_and_make_image_starter_render_in_auto(self):
        for message in ["Generate an image using this prompt: a tiny harbor at dusk",
                        "Create an image from the following prompt: an orange bicycle",
                        "Draw a picture of a bookshop at dusk in watercolor"]:
            result, ask = self.run_model(self.request(message), "1")
            self.assertEqual(result["action"], "generate")
            self.assertEqual(result["instruction"], message)
            ask.assert_called_once()

    def test_auto_renders_a_chosen_idea_without_an_existing_image(self):
        key = "a" * 12
        self.save(key, message="Give me three ideas for a found-footage photo in Tokyo",
                  reply="1. Forest\n2. Train\n3. Mall")
        for message in ["Generate idea 2", "Render the second one", "Draw #2"]:
            result, ask = self.run_model(self.request(message, key), "1")
            self.assertEqual(result["action"], "generate")
            self.assertIn("Train", result["instruction"])
            self.assertNotIn("Forest", result["instruction"])
            ask.assert_called_once()

    def test_auto_distinguishes_edit_acceptance_from_new_image(self):
        photo, plan = "a" * 12, "b" * 12
        self.save(photo)
        self.save(plan, photo, "Write an edit prompt.", reply="Soften the shadows.", offer="edit")
        accepted, _ = self.run_model(self.request("Generate it.", plan), "8")
        self.assertEqual(accepted["action"], "edit")
        self.assertEqual(accepted["images"], [photo + ".png"])
        new, ask = self.run_model(self.request("Generate a new image from that prompt", plan), "1",
                                  "A portrait with soft shadows.")
        self.assertEqual(new["action"], "generate")
        self.assertEqual(new["images"], [])
        self.assertEqual(ask.call_args.args[0], chat.RESOLVE)

    def test_topic_and_image_survive_text_turns_and_restart(self):
        a, b, c, d, other = (x * 12 for x in "abcde")
        self.save(a, message="Three ideas", reply="1. Train\n2. Store\n3. Rooftop")
        self.save(b, a, "Write a prompt for #2", reply="A store in Tokyo.", offer="generate")
        self.save(other, a, "Train", reply="Wrong branch")
        for message in ["Generate it.", "Generate an image based on that prompt", "Yes, please."]:
            result, ask = self.run_model(self.request(message, b), "8")
            self.assertEqual(result, dict(action="generate", decision="accept", instruction="A store in Tokyo.", images=[]))
            ask.assert_called_once()
        self.save(c, b, "Generate it.")
        self.save(d, c, "What would you improve?", reply="Tilt the camera.", offer="edit")
        req = self.request("Yeah do that.", d)
        self.assertNotIn("Wrong branch", str(req))
        self.assertEqual(req["active"], c + ".png")
        result, ask = self.run_model(req, "8")
        self.assertEqual(result["action"], "edit")
        self.assertEqual(result["images"], [c + ".png"])
        self.assertIn("Tilt the camera.", result["instruction"])
        ask.assert_called_once()
        self.assertEqual(chat.route(self.request("Great!", d), Mock(return_value="0")), "chat")
        self.assertEqual(chat.route(self.request("Yes, please.", d), Mock(return_value="8")), "accept")

    def test_images_do_not_leak_across_branches(self):
        a, b, c = (x * 12 for x in "abc")
        upload = "d" * 12 + ".png"
        (self.root / upload).touch()
        self.save(a, message="Studio portrait", init_image=upload)
        self.save(b, a, "Red hat", init_image=a + ".png")
        self.save(c, a, "Green shoes", init_image=a + ".png")
        request = self.request("Bring back the original hat", b)
        self.assertEqual(chat.images_for(request, "edit"), [b + ".png", upload, a + ".png"])
        self.assertEqual(chat.images_for(self.request("A new picture from scratch", b), "generate"), [])
        self.assertNotIn(c + ".png", str(request))

    def test_reordering_and_clarification(self):
        names = [x * 12 + ".png" for x in "abc"]
        for name in names:
            (self.root / name).touch()
        prompt = "Add the man from image 1 to the landscape in image 3."
        request = self.request(prompt, attachments=names, mode="edit")
        result, ask = self.run_model(request, "2,1")
        self.assertEqual(result["images"], [names[2], names[0]])
        self.assertNotIn("images", ask.call_args.kwargs)
        self.assertEqual(result["instruction"], "Add the man from image 2 to the landscape in image 1.")
        self.assertIsNone(chat.choose_canvas(Mock(side_effect=["3,1", "A = man", "3,1"]), prompt, [1, 2, 3]))
        self.assertIsNone(chat.choose_canvas(Mock(side_effect=["99,1", "A = man", "99,1"]), prompt, [1, 2, 3]))
        key = "f" * 12
        self.save(key, message=prompt, reply="Pick the scene.", choices=names)
        chosen, ask = self.run_model(self.request("3", key))
        self.assertEqual(chosen["images"], [names[2], names[0], names[1]])
        self.assertEqual(chosen["instruction"], result["instruction"])
        ask.assert_not_called()
        for reply in ("the third one", "last", "photo 3", "#3"):
            self.assertEqual(self.run_model(self.request(reply, key))[0], chosen)
        invalid, _ = self.run_model(self.request("9", key))
        self.assertEqual(invalid["choices"], names)
        self.assertEqual(invalid["pending_instruction"], prompt)

    def test_thumbnail_id_takes_priority_over_label_and_fails_closed_if_stale(self):
        names = [x * 12 + ".png" for x in "abc"]
        for name in names:
            (self.root / name).touch()
        key = "f" * 12
        self.save(key, reply="Pick a scene.", choices=names,
                  extra_meta=dict(attachments=names, pending_instruction="Move the dog to the park."))
        picked = "c" * 12
        req = {**self.request("Image 1", key), "choice_id": picked}
        result, ask = self.run_model(req)
        ask.assert_not_called()
        self.assertEqual(result["images"], [names[2], names[0], names[1]])
        self.assertEqual(result["instruction"], "Move the dog to the park.")
        for changed in (dict(choice_id="d"*12), dict(mode="chat"), dict(attachments=[names[0]])):
            with self.assertRaises(ValueError):
                self.run_model({**req, **changed})
        (self.root / names[2]).unlink()
        with self.assertRaises(ValueError):
            self.run_model({**self.request("Image 1", key), "choice_id": picked})

    def test_numbered_scene_subject_and_style_across_turns(self):
        names = [x * 12 + ".png" for x in "abcd"]
        parent = None
        for n, name in enumerate(names):
            (self.root / name).touch()
            turn = str(n) * 12
            self.save(turn, parent, reply="Got it.", extra_meta=dict(attachments=[name],
                                                                    first_number=2 if parent else 1))
            parent = turn
        question = ("Take the woman from the first image, put her in the location from the third image, "
                    "and use the drawing style from the last one.")
        for setup in (dict(parent=parent), dict(attachments=names)):
            result, ask = self.run_model(self.request(question, mode="edit", **setup), "2,1,3",
                                         "STYLE|Flat colors\nSCENE|Woman on a sofa\nDETAILS|White robe")
            self.assertEqual(result["images"], [names[2], names[0], names[3]])
            self.assertEqual(result["instruction"], "Take the woman from image 2, put her in the location "
                             "from image 1, and use the drawing style from image 3.")
            self.assertIs(ask.call_args_list[0].args[0], chat.ORDER)
            self.assertIs(ask.call_args_list[1].args[0], chat.refs.ART_BRIEF)
            self.assertEqual(result["style_reference"], 3)
            self.assertIn("Flat colors", json.loads(result["art_caption"])["instruction_caption"]
                          ["style_change_instructions"][0]["desc"])

    def test_edit_one_earlier_render_after_text_cutoff_and_ignore_other_branch(self):
        a, b, c = (x * 12 for x in "abc")
        self.save(a)
        self.save(b, a)
        self.save(c, a)
        parent = b
        for n in range(14):
            key = f"{n:012x}"
            self.save(key, parent, reply="some text")
            parent = key
        request = self.request('Write "Image 2" on the first generated image.', parent, mode="edit")
        self.assertEqual(len(request["previous"]), 24)
        result, ask = self.run_model(request)
        self.assertEqual(result["images"], [a + ".png"])
        self.assertEqual(result["instruction"], 'Write "Image 2" on image 1.')
        ask.assert_not_called()
        result, _ = self.run_model(self.request("Change the third version.", parent, mode="edit"))
        self.assertEqual(result["action"], "chat")
        self.assertNotIn("choices", result)
        self.assertNotIn(c + ".png", str(request))

    def test_lettering_is_opaque_during_binding_source_selection_and_renumbering(self):
        a, b = "a" * 12, "b" * 12
        self.save(a)
        self.save(b, a)
        for literal in ['"Images 1 and 2"', '“First and third photos”', "'From image 1'",
                        "‘Don't use image 2’", "«Images 1 and 3»", '"Image 1\nImage 2"',
                        r'"A \"photo 1\" from image 2"']:
            with self.subTest(literal=literal):
                result, ask = self.run_model(self.request(f"Add {literal} to image 2.", b, mode="edit"))
                self.assertEqual(result["instruction"], f"Add {literal} to image 1.")
                self.assertEqual(result["images"], [b + ".png"])
                ask.assert_not_called()
        plan, _ = self.run_model(self.request('Write "From Paris" on the first photo.', b, mode="edit"))
        self.assertEqual(plan["images"], [a + ".png"])
        text = 'Compare images 1 and 2. Add "images 2 and 3" to image 2.'
        result, ask = self.run_model(self.request(text, b, mode="edit"), "2,1")
        self.assertNotIn("images 2 and 3", ask.call_args.args[1])
        self.assertEqual(result["instruction"], 'Compare image 2 and image 1. Add "images 2 and 3" to image 1.')
        self.assertEqual(result["images"], [b + ".png", a + ".png"])

    def test_grouped_references_can_skip_images_and_leave_quoted_lists_alone(self):
        files = [c * 12 + ".png" for c in "abcd"]
        for group in ("images 1, 3 and 4", "first, third, and last photos"):
            message = f'Compare {group}. Keep "images 1, 2, 3" visible.'
            bound = chat.refs.bind(self.request(message, attachments=files), "chat")
            self.assertEqual(bound.files, [files[0], files[2], files[3]])
            self.assertEqual(bound.labels, [1, 3, 4])
            self.assertIn('"images 1, 2, 3"', bound.compact())
            self.assertIn("image 3", bound.compact())

    def test_numbered_chat_and_accepted_offer_keep_the_same_images(self):
        files = [x * 12 + ".png" for x in "abcd"]
        for name in files:
            (self.root / name).touch()
        question = "Write a prompt for a dog from the second picture on the sofa from the fourth image."
        prompt = "Put the dog from image 2 on the sofa in image 4."
        response, ask = self.run_model(self.request(question, attachments=files), "6", prompt, "1")
        self.assertEqual(ask.call_args_list[1].kwargs["labels"], [2, 4])
        self.assertEqual(response["offer_refs"]["files"], [files[1], files[3]])
        self.save_reply("e"*12, None, question, response, attachments=files)
        result, _ = self.run_model(self.request("Generate it.", "e"*12), "8", "2,1")
        self.assertEqual(result["images"], [files[3], files[1]])
        self.assertEqual(result["instruction"], "Put the dog from image 2 on the sofa in image 1.")

    def test_all_discussed_uploads_survive_prompt_and_approval(self):
        files = [f"{i:012x}.png" for i in range(8)]
        for name in files:
            (self.root / name).touch()
        discussion, proposal = "a" * 12, "b" * 12
        self.save(discussion, reply="Eight different birds.", extra_meta=dict(attachments=files))
        question = "Write a prompt for a mural with all these birds."
        result, _ = self.run_model(self.request(question, discussion), "6", "A mural of all eight birds.", "1")
        self.assertEqual(result["offer_refs"], dict(files=files, labels=list(range(1, 9))))
        self.save_reply(proposal, discussion, question, result)
        accepted, _ = self.run_model(self.request("Generate it", proposal), "8")
        self.assertEqual(accepted["images"], files)
        self.assertEqual(accepted["instruction"], result["reply"])

    def test_missing_proposal_source_cannot_silently_change_edit_target(self):
        older, active, review = self.review_older_image()
        (self.root / (older + ".png")).unlink()
        explanation, _ = self.run_model(self.request("Why?", review), "5", "It reduces glare.")
        self.assertNotIn("offer", explanation)
        for mode, button, answers in [("auto", False, ["8"]), ("edit", True, [])]:
            with self.subTest(mode=mode):
                req = self.request("Do it", review, mode=mode, accept_offer=button)
                self.assertEqual(req["active"], active + ".png")
                result, _ = self.run_model(req, *answers)
                self.assertEqual(result["action"], "chat")
                self.assertIn("missing", result["reply"])
                self.assertNotIn("images", result)

    def test_missing_image_does_not_renumber_later_references(self):
        a, b, c = (x * 12 + ".png" for x in "abc")
        for name in (a, c):
            (self.root / name).touch()
        self.save("d"*12, reply="Three pictures.", extra_meta=dict(attachments=[a,b,c]))
        result, _ = self.run_model(self.request("Remove cars from the third photo.", "d"*12, mode="edit"))
        self.assertEqual(result["images"], [c])
        for phrase in ("image 2", "photo 7", "the second image"):
            result, ask = self.run_model(self.request("Edit " + phrase, "d"*12, mode="edit"))
            self.assertEqual(result["action"], "chat")
            self.assertIn(phrase, result["reply"])
            ask.assert_not_called()

    def test_visual_matching_and_uncertain_canvas(self):
        files = [x * 12 + ".png" for x in "abcd"]
        req = self.request("Put the woman on the couch in the style of the poster.", attachments=files)
        with patch.object(chat, "read_images", return_value=files), patch.object(chat, "decoder", return_value=Mock(
                side_effect=["2", "3,4", "Scene: couch\nSource: woman\nStyle: poster", "2,4,1", "malformed brief"])):
            result = chat.respond(None, req, Mock(), Mock())
        self.assertEqual(result["images"], [files[2], files[0], files[3]])
        self.assertNotIn("art_caption", result)
        for matched in ("1,4", "0,4", "5,4", "3,3", "N/A"):
            choose = Mock(side_effect=["3,4", "Scene: couch\nSource: woman", matched])
            self.assertIsNone(chat.choose_canvas(choose, "Move her", files))

    def test_first_position_preference_is_not_agreement(self):
        prompt = "In one of these posters, make the train blue."
        for files in (["left", "right"], ["right", "left"]):
            ask = Mock(side_effect=["1,2", "Scene: train", "1,2"])
            self.assertIsNone(chat.choose_canvas(ask, prompt, files))
            self.assertEqual(ask.call_args_list[0].kwargs["images"], files)
            self.assertEqual(ask.call_args.kwargs["images"], files[::-1])
            ask = Mock(side_effect=["1", "Scene: train", "2"])
            self.assertEqual(chat.choose_canvas(ask, prompt, files), ([0], None))

    def test_live_badges_and_pinned_canvas_take_priority(self):
        a, b = (x * 12 for x in "ab")
        upload = "c"*12 + ".png"
        self.save(a)
        self.save(b, a)
        req = self.request("Move the dog from #2 to image 1.", b, [upload], "edit")
        result, _ = self.run_model(req, "1,2")
        self.assertEqual(result["images"], [b + ".png", upload])
        req["pinned"] = a + ".png"
        pinned, ask = self.run_model(req)
        self.assertEqual(pinned["images"], [a + ".png", upload])
        ask.assert_not_called()

    def test_selected_idea_is_not_a_photo_number(self):
        self.save("a" * 12)
        self.save("b" * 12, "a"*12, "Give me two ideas", reply="1. Forest\n2. Train")
        for question in ("Render the second one.", "Draw #2"):
            plan, _ = self.run_model(self.request(question, "b"*12), "1")
            self.assertEqual(plan["action"], "generate")
            self.assertEqual(plan["images"], [])
            self.assertIn("Train", plan["instruction"])
            self.assertNotIn("Forest", plan["instruction"])

    def test_bare_number_after_unrelated_chat_does_not_force_a_render(self):
        self.save("a"*12, message="Give me two ideas for lunch", reply="1. Soup\n2. Toast")
        self.assertEqual(chat.route(self.request("2", "a"*12), Mock(return_value="0")), "chat")

    def test_only_global_style_transfers_change_the_rendering_path(self):
        style = chat.refs.global_style
        self.assertEqual(style("Use the art style of image 3.", 3), 3)
        self.assertEqual(style("Use image 2 for style.", 3), 2)
        self.assertEqual(style("Match the drawing style of the poster.", 3, 3), 3)
        self.assertIsNone(style("Match the style of image 2.", 2))
        self.assertIsNone(style("Match the style of image 7.", 3))
        self.assertIsNone(style("Apply the style of image 3 only on the sign.", 3))
        self.assertIsNone(style("Use the hair style of image 3.", 3))
        self.assertIsNone(style('Add "art style of image 3" in bold.', 3))
        self.assertEqual(server.engine46.content_size((512, 512)), (224, 224))
        self.assertEqual(server.engine46.content_size((1024, 512)), (320, 160))

    def test_selected_idea_inherits_the_discussed_photo(self):
        dog, couch = "d"*12 + ".png", "c"*12 + ".png"
        for source in (dog, couch):
            (self.root / source).touch()
        question = "Give me two poster ideas using the second photo"
        result, _ = self.run_model(self.request(question, attachments=[couch, dog]), "7", "1. Yoga\n2. Rain")
        self.save("a"*12, message=question, reply=result["reply"],
                  extra_meta=dict(attachments=[couch, dog], focus_refs=result["focus_refs"]))
        plan, _ = self.run_model(self.request("Render the first one", "a"*12), "1")
        self.assertEqual(plan["images"], [dog])
        self.assertIn("Yoga", plan["instruction"])
        self.assertNotIn("Rain", plan["instruction"])

    def test_previous_upload_and_new_destination(self):
        first, second, fresh = (x * 12 + ".png" for x in "abc")
        for source in (first, second):
            (self.root / source).touch()
        self.save("d"*12, reply="Both pictures.", extra_meta=dict(attachments=[first, second]))
        question = "Put the dog from the second upload in the new room."
        plan, _ = self.run_model(self.request(question, "d"*12, [fresh], "edit"), "2,1")
        self.assertEqual(plan["images"], [fresh, second])
        self.assertIn("from image 2", plan["instruction"])
        self.assertIn("destination is image 1", plan["instruction"])

    def test_edit_history_omits_unapplied_feedback(self):
        a, b, c = (x * 12 for x in "abc")
        self.save(a, message="Original scene")
        self.save(b, a, "Add a horse?", reply="Perhaps.")
        self.save(c, b, "Change the sky", init_image=a + ".png")
        with patch.object(server, "OUTPUT_DIR", self.root):
            self.assertEqual(server.recent_edit_requests(c), ["Original scene", "Change the sky"])
            # The user can refer back to a previous version after another edit.
            self.save("d" * 12, c, "Change the original", init_image=a + ".png")
            self.assertEqual(server.recent_edit_requests("d" * 12), ["Original scene", "Change the original"])

    def test_new_composition_can_recall_uploads_without_pinning_a_canvas(self):
        photos = [x * 12 + ".png" for x in "abc"]
        for name in photos:
            (self.root / name).touch()
        key = "d" * 12
        self.save(key, message="Tell me about these", reply="Three pictures.", reference_images=photos)
        req = self.request("Draw a new poster using these", key, mode="generate")
        self.assertEqual(chat.images_for(req, "generate"), photos)
        req = self.request("Draw something new from scratch", key, mode="generate")
        self.assertEqual(chat.images_for(req, "generate"), [])

    def test_discussing_a_second_picture_keeps_the_canvas_and_numbering(self):
        photo, chat_id, offer_id, rendered = (x * 12 for x in "abcd")
        upload = "e" * 12 + ".png"
        (self.root / upload).touch()
        self.save(photo, message="A dog")
        self.save(chat_id, photo, "Would this hat suit him?", reply="The red hat would work.",
                  extra_meta=dict(attachments=[upload], first_number=2))
        self.save(offer_id, chat_id, "Write a prompt for that.", reply="Dog with a red hat.", offer="generate")
        for action in ("chat", "edit"):
            req = self.request("What about the red one?", offer_id)
            self.assertEqual(req["active"], photo + ".png")
            self.assertEqual(chat.images_for(req, action), [photo + ".png", upload])
        # Earlier releases saved the offer without its reference metadata.
        plan, _ = self.run_model(self.request("Generate it.", offer_id), "8")
        self.assertEqual(plan["images"], [photo + ".png", upload])
        self.save(rendered, offer_id, "Generate it.", extra_meta=dict(attachments=[]))
        req = self.request("Make it larger.", rendered)
        self.assertEqual(chat.images_for(req, "edit"), [rendered + ".png"])
        req = self.request("Use the hat from photo #2 again.", rendered)
        self.assertIn(upload, chat.images_for(req, "edit"))

    def test_numbered_idea_uses_only_the_chosen_concept(self):
        key = "e" * 12
        self.save(key, message="Give me two Tokyo scenes.", reply="1. The train\n2. The store")
        plan, ask = self.run_model(self.request("Render the second one.", key), "1")
        ask.assert_called_once()
        self.assertEqual(plan["action"], "generate")
        self.assertIn("Tokyo", plan["instruction"])
        self.assertIn("The store", plan["instruction"])
        self.assertNotIn("The train", plan["instruction"])
        answer, ask = self.run_model(self.request("Write a prompt for the second one.", key),
                                     "6", "A tiny store in Tokyo.", "1")
        self.assertEqual(answer["offer"], "generate")
        self.assertIn("The store", ask.call_args_list[1].args[1])
        self.assertNotIn("The train", ask.call_args_list[1].args[1])
        self.assertNotIn("The train", str(ask.call_args_list[1].kwargs["history"]))

    def test_idea_selection_keeps_the_users_new_art_direction(self):
        key = "a" * 12
        self.save(key, message="Give me two poster ideas.", reply="1. A lighthouse\n2. A train at sunrise")
        question = "I like the second one. Could we try it in gouache?"
        result, _ = self.run_model(self.request(question, key), "1")
        self.assertIn("A train at sunrise", result["instruction"])
        self.assertIn("gouache", result["instruction"])
        self.assertNotIn("lighthouse", result["instruction"])

    def test_hex_colors_after_a_list_are_neither_ideas_nor_pictures(self):
        photo, ideas = "a" * 12, "b" * 12
        self.save(photo)
        self.save(ideas, photo, "Ideas?", reply="1. Forest\n2. Train")
        for message in ("Change the background to #333.", "Change the sky in image 1 to #333."):
            with self.subTest(message=message):
                req = self.request(message, ideas)
                self.assertIsNone(chat.refs.idea_number(message, req["previous"]))
                result, _ = self.run_model(req, "2")
                self.assertEqual(result["action"], "edit")
                self.assertEqual(result["images"], [photo + ".png"])
                self.assertIn("#333", result["instruction"])
        message = "Render the second one with a #333 background."
        selected, _ = self.run_model(self.request(message, ideas), "1")
        self.assertIn("#333", selected["instruction"])
        self.assertIn("Train", selected["instruction"])
        self.assertNotIn("Forest", selected["instruction"])

    def test_missing_parent_and_cycles(self):
        for parent in ["../parent", "missing", "1" * 12]:
            with self.assertRaises(ValueError):
                self.request("Hello", parent)
        key = "a" * 12
        self.save(key, key, reply="Hi.")
        self.assertEqual(len(self.request("Hello", key)["previous"]), 2)


if __name__ == "__main__":
    unittest.main()
