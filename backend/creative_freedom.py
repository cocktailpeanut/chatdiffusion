"""Which of Ideogram's own writer passes describe a new picture made from text.

Low runs the caption pass alone. High runs the brief and then the caption.
Reference edits always use Ideogram's edit instructions.
"""

import json


LEVELS = ("low", "high")
DEFAULT = "low"


def single_pass(writer, prompt, width, height, seed, ig=None):
    """Use the installed Magic Prompt caption pass with the resolved prompt as its brief.
    ig supplies the system prompt and helpers: ComfyUI's Ideogram module, or the MLX writer's."""
    if ig is None:
        from comfy_extras import nodes_ideogram4 as ig

    ratio = ig.magic_prompt_aspect_ratio(width, height)
    tokens = writer.tokenize(f"Aspect ratio: {ratio}\nPrompt: {prompt}", images=[],
                             system_prompt=ig.MAGIC_PROMPT_T2I_CAPTION, min_length=1)
    ids = writer.generate(tokens, do_sample=True, max_length=2048, temperature=0.7,
                          top_k=20, top_p=0.8, seed=seed)
    caption = ig.extract_first_json_object(writer.decode(ids).strip())
    if not isinstance(caption, dict) or not isinstance(caption.get("high_level_description"), str):
        raise ValueError("Magic Prompt couldn't prepare the image. Try High or a different prompt.")
    caption.pop("aspect_ratio", None)
    comp = caption.get("compositional_deconstruction")
    if isinstance(comp, dict) and isinstance(comp.get("elements"), list):
        comp["elements"] = [{k: entry[k] for k in [*ig.ELEMENT_KEYS, *entry] if k in entry and k != "bbox"}
                            for entry in comp["elements"] if isinstance(entry, dict)]
    return json.dumps(caption, ensure_ascii=False, separators=(",", ":"))
