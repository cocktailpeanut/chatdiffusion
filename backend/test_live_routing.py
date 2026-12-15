"""Opt-in routing checks. Reads local weights and uses synthetic conversations only."""
import os
import statistics
import time
import unittest

import conversation as chat


def turn(question, reply):
    return [["user", question], ["assistant", reply]]


first = []
art = turn("Generate a lighthouse after a storm.", "[Image rendered: A lighthouse after a storm.]")
critique = art + turn("What would you improve?",
                      "I would warm the light in the window and soften the distant clouds.")
plans = turn("Give me three ideas for a travel poster.",
             "1. A lighthouse after a storm.\n2. A sunrise train crossing a viaduct.\n3. A crowded night market.")
pitch = plans + turn("Write an image prompt for the second one.",
                     "A vintage travel poster of a passenger train crossing a high stone viaduct at sunrise.")
rewrite = plans + turn("Which slogan would work best?",
                       "Would you like me to write three shorter slogans for the train concept?")
crop = art + turn("The sky looks empty. Any ideas?", "I could add a few passing gulls above the water.")

poster = turn('What does the poster say, and what color is the train? Please just describe it.',
         'The poster says "NIGHT RAIL" in large white letters. The train is yellow.') + \
    turn('Brainstorm two ways to change only the train color, one of them emerald green. Keep this a discussion.',
         '1. Swap the train’s yellow paint for a rich, saturated emerald green — bold and nature-inspired, instantly elevating the poster’s mood.\n\n2. Apply a translucent emerald green overlay over the train while keeping its original yellow base visible — creating a layered, modern, slightly vintage effect.')

proposal_request = "I like emerald green. Propose the exact edit while keeping the lettering, bridge, and lighting unchanged."
# Preserve the live Qwen history. Different wording in the brainstorming turn
# can cause a plain approval to be misclassified as an instruction to revise.
pending_poster = (
    turn(poster[0][1], 'The poster says "NIGHT RAIL" in white text at the top. The train is yellow.')
    + turn(poster[2][1], "1. Replace the current yellow train with a vibrant emerald green, keeping all other poster elements unchanged.\n\n"
           "2. Shift the train’s color to a metallic teal-green — a cool, modern alternative to emerald, still distinct but slightly more subdued.")
    + turn(proposal_request, "I’d change the train’s color to emerald green, matching the original shape, lighting, and shadows precisely. "
           "I’d leave the lettering, bridge, and overall composition untouched to preserve the poster’s original design and mood.")
)

# C = words, G = generate, E = edit. The primary regression is words vs pixels.
CASES = [
    ("C", poster, proposal_request),
    ("C", poster, 'Suggest a precise change for the train, keeping the lettering as it is.'),
    ("C", poster, 'Write a proposal for how to make the sky lighter.'),
    ("C", poster, 'Draft the specific adjustments to the colors for my review.'),
    ("C", poster, 'Explain how you would change the train color. Wait for me to approve it.'),
    ("E", poster, 'I like emerald green. Make that change while keeping the lettering intact.'),
    ("E", poster, 'Please recolor the train to emerald green now.'),
    ("E", poster, 'Try the second option on the actual poster.'),
    ("E", poster, "Let's do the emerald green version."),
    ("E", poster, 'Go ahead and make the sky lighter, keep the text unchanged.'),
    ("C", first, "Give me three ideas for a travel poster."),
    ("C", plans, "Write an image prompt for the second one."),
    ("G", pitch, "Generate it."),
    ("G", plans, "I like the second one. Could we try it in gouache?"),
    ("C", art, "What would you improve about this image?"),
    ("E", critique, "Yeah, do that."),
    ("E", critique, "Just the light, leave the sky alone."),
    ("C", critique, "Why would that work?"),
    ("C", critique, "How would you do it?"),
    ("C", critique, "What if the light was red? Just thinking out loud."),
    ("G", art, "Let's start over. A paper cutout of a whale in space."),
    ("G", art, "Make a poster that says \"How can we help?\""),
    ("C", art, "Add 5 to 10."),
    ("C", art, "Put this sentence into French: Hello world."),
    ("E", art, "Add a boat to the water."),
    ("E", art, "Could you make it feel more like a woodcut?"),
    ("C", art, "Don't edit anything yet. Explain how I could change the color of the sea."),
    ("G", first, "Draw a poster that says \"How can we help?\""),
    ("E", art, "Put the lighthouse on a snowy hill."),
    ("E", critique, "Show me what that would look like."),
    ("G", plans, "Generate the second one."),
    ("C", pitch, "Can you make the prompt shorter?"),
    ("C", first, "How does a camera aperture work?"),
    ("G", first, "Please render a watercolor of a tea shop."),
    ("C", first, "Draft a prompt for a diagram of a cell."),
    ("G", first, "A moody black and white photograph of a vintage bicycle in the rain."),
    ("C", first, "How do I get better at drawing hands?"),
    ("G", first, "Can you draw me a birthday card for Sam?"),
    ("C", pitch, "Don't generate it yet."),
    ("C", critique, "Don't do it yet."),
    ("C", critique, "Actually, don't."),
    ("C", critique, "No thanks."),
    ("C", critique, "I love this."),
    ("C", pitch, "Let's hold off."),
    ("C", critique, "Make the wording punchier."),
    ("C", critique, "Why would that help?"),
    ("E", critique, "OK, do it."),
    ("G", pitch, "Yes, please."),
    ("C", art, "Describe the image in one sentence."),
    ("E", art, "Make the water more turbulent and keep the lighthouse as is."),
    ("C", art, "Could this be a real photo?"),
    ("E", art, "Same shot but at sunset, please."),
    ("C", art, "What are some different ways we could crop this?"),
    ("G", art, "Generate a completely new image of an astronaut on Mars."),
    ("C", pitch, "Great. What would be a good caption for that?"),
    ("G", pitch, "Let's see the result."),
    ("C", pitch, "Make the wording more concise."),
    ("G", pitch, "Turn that into an image for me."),
    ("C", crop, "Tell me more about the gulls first."),
    ("E", crop, "Go ahead."),
    ("C", rewrite, "Go ahead."),
    ("C", rewrite, "Yeah, do that."),
    ("E", crop, "Yes, add them."),
    ("G", plans, "Render option 3."),
    ("C", plans, "Describe the third one in more detail."),
    ("E", art, "Remove the clouds."),
    ("C", art, "¿Qué colores ves en esta imagen?"),
    ("E", art, "Cambia el cielo a azul."),
    ("G", first, "Dessine un chat dans un jardin."),
    ("C", first, "Donne-moi trois idées pour une affiche de voyage."),
    ("C", art, "この写真の構図について教えて。"),
    ("E", art, "背景を夕焼けに変えて。"),
    ("E", pending_poster, "Apply that change."),
    ("E", pending_poster, "Do it, but make the train blue instead."),
    ("C", pending_poster, "Don't apply that yet."),
    ("C", pending_poster, "Would the lettering still be clear?"),
]


@unittest.skipUnless(os.environ.get("CHATDIFFUSION_LIVE") == "1", "requires local Qwen weights")
class LocalRoutingTests(unittest.TestCase):
    def test_real_auto_decisions(self):
        os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", TQDM_DISABLE="1")
        import engine46
        import torch

        times = []
        with torch.inference_mode():
            engine46.configure()
            ask = chat.decoder(engine46.load_encoder(), 42)
            for expected, history, message in CASES:
                active = history in (art, critique, crop, poster, pending_poster)
                offer = "edit" if history in (critique, crop, pending_poster) else "generate" if history == pitch else None
                req = dict(mode="auto", previous=history, message=message, attachments=[],
                           active="a" * 12 + ".png" if active else None, offer=offer)
                start = time.monotonic()
                intent = chat.route(req, ask)
                times.append(time.monotonic() - start)
                action = offer if intent == "accept" else intent
                with self.subTest(message=message, decision=intent):
                    actual = {"generate": "G", "edit": "E"}.get(action, "C")
                    self.assertEqual(actual, expected)
                    if offer and message in ("Generate it.", "Yeah, do that.", "Apply that change."):
                        self.assertEqual(intent, "accept")
                    if message in ("Do it, but make the train blue instead.", "Just the light, leave the sky alone."):
                        self.assertEqual(intent, "edit")
                    if message == "Why would that help?":
                        self.assertEqual(intent, "followup")
        print(f"{len(times)} decisions, warm median {statistics.median(times[1:])*1000:.0f} ms")


if __name__ == "__main__":
    unittest.main()
