"""Check button eligibility against completed replies without a renderer or personal history."""

import os
import statistics
import time
import unittest

import reply_actions


class ActionTests(unittest.TestCase):
    def test_legacy_offers_and_numbered_choices(self):
        self.assertEqual(reply_actions.suggestions(dict(offer="edit", reply="Remove glare.")),
                         [{"type": "edit", "instruction": "Remove glare."}])
        files = ["a" * 12 + ".png", "b" * 12 + ".png"]
        self.assertEqual(reply_actions.suggestions(dict(choices=files)),
                         [{"type": "select_image", "image_id": name[:-4]} for name in files])

    def test_invalid_offers_and_choices_do_not_produce_buttons(self):
        for item in [dict(offer="unknown", reply="Apply changes"), dict(offer="edit", reply=""),
                     dict(choices=["a"*12 + ".png", "not a file"]), dict(choices="broken"),
                     dict(reply="Generate image. Apply changes.")]:
            self.assertEqual(reply_actions.suggestions(item), [])

    def test_skip_checks_for_ordinary_conversation_and_direct_actions(self):
        for intent in ("chat", "ideas", "generate", "edit", "accept"):
            self.assertIsNone(reply_actions.candidate(intent, None, True))


# Each example contains the expected decision, an optional pending proposal,
# the user message and the finished reply. The same question can lead to a
# concrete plan, open alternatives, or a recommendation to stop.
EXAMPLES = {
    "edit": [
        (True, "What would you improve?",
         "Soften the shadows. Preserve the rim light."),
        (True, "How would you do it?",
         "I’d warm the light in the window and soften the distant clouds."),
        (False, "What would you improve?",
         "The composition is balanced. I wouldn’t change anything."),
        (False, "What would you improve?",
         "You could either crop it tightly to focus on the face or zoom out to show the environment."),
        (False, "Ideas for my photo?",
         "1. Give it a warm sunrise.\n2. Make it a cold moonlit scene.\nWhich do you prefer?"),
        (True, "What would you improve?",
         "The colors are already great. I’d remove the distracting power line in the top left to simplify the composition."),
        (False, "Does this need work?",
         "It could be more visually interesting."),
        (False, "What colors are visible?",
         "A vivid red scarf and a blue coat."),
        (False, "What would you do?",
         "Which person should I remove, the one on the left or the right?"),
        (True, "Qu’est-ce que tu améliorerais ?",
         "Je réduirais les reflets sur le lac et éclaircirais le ciel."),
        (True, "Any suggestions?",
         "1. Straighten the horizon.\n2. Reduce glare on the water.\n3. Keep the original crop."),
        (True, "What would you change?",
         "Add a subtle color splash — perhaps warm pink or magenta — to the cherry blossoms to contrast with the monochrome street and highlight the seasonal beauty."),
        (False, "How is this?",
         "It looks good, but I might edit it later."),
        (False, "Tell me about the colors.",
         "The light is already warm. I would not make it warmer, because the skin tones would look orange."),
        (False, "What would you do with this?",
         "I can help you change the background. Would you prefer a garden or a neon city?"),
        (False, "What do you think?",
         "1. Keep the current composition.\n2. Leave the sky untouched.\n3. No changes needed."),
        (True, "What edits?",
         "Keep the poster unchanged except for replacing the text with “CAFÉ 24”."),
        (False, "What would you improve?",
         "We could go warmer and more intimate or cooler and more mysterious. Both would work."),
        (False, "What should I change?",
         "It's already well-composed and the highlights look perfect."),
        (False, "What should I change?",
         "¿Quieres que quite las nubes o que cambie el cielo?"),
        (True, "What should I change?",
         "Elimina las nubes y conserva la iluminación original."),
        (True, "Do you have feedback?",
         "A little fill light on the subject’s face would help."),
        (False, "Describe this",
         "A picture of a dog in a sunny park."),
        (False, "What do you suggest?",
         "Maybe we could do something about the colors, but I am not sure what."),
        (False, "Which would work?",
         "I don't know. Could you upload the photo?"),
    ],
    "keep": [
        (True, "The cherry blossoms could be slightly more saturated to contrast with the monochrome background and draw more attention to the seasonal beauty.",
         "Why would that help? Explain in a sentence.",
         "Brighter cherry blossoms would pop against the neon backdrop, creating a stronger visual anchor and enhancing the emotional contrast between nature and urban energy."),
        (True, "Increase contrast around the flowers.", "Why would that help?",
         "The contrast brings the viewer's attention to the petals."),
        (False, "Brighten the face.", "I changed my mind, let's drop that idea.",
         "Okay, we can leave it as it is."),
        (True, "Lighten the shadows a little to bring out the detail.", "Summarize it.",
         "Lift shadows slightly."),
        (False, "Brighten the face.", "Why would that help?",
         "Actually I'd leave it as-is. There's nothing to change."),
        (False, "Crop the frame tightly around the bird.", "Summarize it.",
         "Zoom out to show more of the landscape."),
        (False, "Soften the shadows.", "Why would that work?",
         "Warming the sky makes the landscape feel like sunset."),
        (True, "Remove the busy background from the portrait.", "Why?",
         "It would draw the viewer's attention to her expression."),
        (True, "Watercolor of a lone cabin beside a lake at dawn.", "Why watercolor?",
         "Its soft edges would give the lake and mist a quiet, dreamlike quality."),
        (False, "Keep only the cabin by the lake.", "Would it still work with people?",
         "Let's add a family paddling a canoe across the water instead."),
        (False, "Add a rim light to the subject.", "Why would that help?",
         "We could use either a rim light or a strong front light. Which do you prefer?"),
    ],
    "prompt": [
        (True, "Write a prompt using image 2 as the subject.",
         "Place the dog from image 2 onto the sofa from image 4."),
        (True, "Write a travel prompt.",
         "A vintage poster of a train crossing a stone viaduct at sunrise."),
        (True, "Write a brief for a picture",
         "A white poodle in a red barn."),
        (True, "Write a prompt combining my uploads.",
         "Move the cat from photo 4 into the room in photo 2. Keep the lighting from photo 2."),
        (False, "Write me a prompt.",
         "I can't write a prompt for that."),
        (False, "Write a prompt.",
         "Which style do you want?"),
        (False, "Write two prompts.",
         "A lighthouse by the sea.\n\nOr a futuristic space station."),
        (False, "Write a prompt.",
         "Try using descriptive nouns and give the location and lighting."),
        (True, "Turn that into an edit prompt.",
         "Soften the glare on the car."),
        (True, "Write a one sentence image prompt for the second one.",
         "Neon-lit streets of Tokyo at night, rain-slicked pavement reflecting glowing signs, a lone traveler pauses under a cherry blossom tree — “City That Never Sleeps – Discover Neon Dreams.”"),
        (False, "Write an image prompt",
         "1. Oil painting of a red apple.\n2. Photograph of a blue car."),
    ],
}


@unittest.skipUnless(os.environ.get("CHATDIFFUSION_LIVE") == "1", "requires local Qwen weights")
class LiveActionTests(unittest.TestCase):
    def test_action_decisions(self):
        os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", TQDM_DISABLE="1")
        import conversation
        import engine46
        import torch

        times = []
        with torch.inference_mode():
            engine46.configure()
            ask = conversation.decoder(engine46.load_encoder(), 42)
            for check, examples in EXAMPLES.items():
                for expected, *prior, user, reply in examples:
                    with self.subTest(check=check, reply=reply):
                        start = time.monotonic()
                        actual = reply_actions.confirm(ask, check, user, reply, *prior)
                        times.append(time.monotonic() - start)
                        self.assertEqual(actual, expected)
        print(f"{len(times)} action checks, warm median {statistics.median(times[1:])*1000:.0f} ms")


if __name__ == "__main__":
    unittest.main()
