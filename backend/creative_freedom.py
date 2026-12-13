"""Prompt preparation for text-to-image. Reference edits use Ideogram's own instructions."""

import json
import re

LEVELS = ("low", "medium", "high")
DEFAULT = "low"


def selected_idea(message, history):
    """Avoid sending all the competing concepts to Qwen for an unambiguous list selection."""
    pick = re.fullmatch(r"(?:(?:render|generate|draw|make)\s+)?(?:(?:option|idea)\s+)?#?(\d+)[.!]?",
                        message.strip(), re.I)
    if not pick or len(history) < 2:
        return None
    reply = history[-1][1]
    headings = list(re.finditer(r"(?m)^[ \t]*(\d+)[.)][ \t]+", reply))
    matches = [i for i, h in enumerate(headings) if h[1] == pick[1]]
    if len(headings) < 2 or len(matches) != 1:
        return None
    index = matches[0]
    end = headings[index + 1].start() if index + 1 < len(headings) else len(reply)
    selection = reply[headings[index].end():end].strip()
    # Retain common art direction, but omit closing offers and questions.
    tail = reply[headings[-1].end():].strip().split("\n\n")[1:]
    shared = [p for p in tail if re.match(r"^(each |all |style\b|use )", p.strip(), re.I)]
    if index == len(headings) - 1:
        selection = "\n\n".join(p for p in selection.split("\n\n") if p not in shared and
                                not re.match(r"^(?:want |would you |which |let me know)", p.strip(), re.I))
    if not selection:
        return None
    parts = ["Shared art direction: " + history[-2][1], reply[:headings[0].start()].strip(),
             *shared, "Only draw this selected scene:", selection]
    return "\n".join(p for p in parts if p)


SYSTEM = """Convert the supplied visual brief into one image description. Do not write a story or add new concepts. Use the supplied artistic style and scene. Preserve the requested medium, style, subject count, location and mood. Respect monochrome or other palette restrictions throughout. Describe the decisive visible instant, spatial layout and the requested visual details, with a clear focal point. Do not add a title, dialogue, labels or a watermark. Only specify lettering when the user or accepted prompt explicitly wants visible words, copying them exactly. Sound and spoken dialogue are not visible lettering.
Output only short lines in the following format, in English except literal lettering. The first two lines are mandatory. Use 2 to 5 OBJECT lines, one per distinct visual subject. Use at most 160 words. No markdown or commentary.
SCENE|{scene}
BACKGROUND|Location, perspective, lighting, atmosphere, texture and color palette
OBJECT|The main visible subject, location in frame, appearance and action
OBJECT|Another specific visual subject, its position and details
"""
LETTERING = """Only for explicitly requested printed words append a line in this format
LETTERING|exact words|placement, typography and appearance"""
# Quoted dialogue and the name of a brainstormed idea are not requests for subtitles.
PRINT = re.compile(r"\b(?:lettering|typography|headline|captions?|slogan|(?:sub)?titles?|"
                   r"text|inscription|speech bubble|signage|labels?|sign|billboard|logo|"
                   r"(?:poster|shirt|banner) (?:says|reads|reading|saying)|write|printed words)\b", re.I)


def compact_description(source, lines, lettering):
    """Construct JSON ourselves. Never render suggested lettering absent from the request."""
    fields, elements = {}, []
    for line in lines.splitlines():
        key, _, value = line.strip().partition("|")
        value = value.strip()
        if not value:
            continue
        if key in ("SCENE", "BACKGROUND"):
            fields.setdefault(key, value)
        elif key == "OBJECT":
            elements.append({"type": "obj", "desc": value})
        elif key == "LETTERING" and lettering:
            literal, _, description = value.rpartition("|")
            literal = literal.strip()
            if literal and description.strip() and literal in source:
                elements.append({"type": "text", "text": literal, "desc": description.strip()})
    if not fields.get("SCENE") or not fields.get("BACKGROUND") or not elements:
        # Retain the user's exact words if a model response was malformed or incomplete.
        return {"high_level_description": source}
    return {"high_level_description": fields["SCENE"],
            "compositional_deconstruction": {"background": fields["BACKGROUND"], "elements": elements}}


def direct(ask, prompt, width, height, on_tokens):
    shared = prompt.startswith("Shared art direction:")
    scene = ("Copy the specific style or artist name from the shared art direction verbatim, then "
             "describe the chosen subject, action and medium in one complete sentence" if shared else
             "One complete sentence including the chosen subject, action, visual style and medium")
    lettering = bool(PRINT.search(prompt))
    system = SYSTEM.format(scene=scene) + (LETTERING if lettering else
                                           "End after the OBJECT lines. There is no lettering in this image.")
    directive = ("Use the exact requested style name in SCENE. Apply shared instructions throughout this scene:"
                 if shared else "Keep this subject and artistic medium:")
    raw = ask(system, f"Plan one still at {width} x {height}. {directive}\n{prompt}", limit=490, on_tokens=on_tokens)
    return json.dumps(compact_description(prompt, raw, lettering), ensure_ascii=False, separators=(",", ":"))


def single_pass(writer, prompt, width, height, seed):
    """Use the installed Magic Prompt caption pass with the resolved prompt as its brief."""
    from comfy_extras import nodes_ideogram4 as ig

    ratio = ig.magic_prompt_aspect_ratio(width, height)
    tokens = writer.tokenize(f"Aspect ratio: {ratio}\nPrompt: {prompt}", images=[],
                             system_prompt=ig.MAGIC_PROMPT_T2I_CAPTION, min_length=1)
    ids = writer.generate(tokens, do_sample=True, max_length=2048, temperature=0.7,
                          top_k=20, top_p=0.8, seed=seed)
    caption = ig.extract_first_json_object(writer.decode(ids).strip())
    if not isinstance(caption, dict) or not isinstance(caption.get("high_level_description"), str):
        raise ValueError("Magic Prompt couldn't prepare the image. Try Low or a different prompt.")
    caption.pop("aspect_ratio", None)
    comp = caption.get("compositional_deconstruction")
    if isinstance(comp, dict) and isinstance(comp.get("elements"), list):
        comp["elements"] = [{k: entry[k] for k in [*ig.ELEMENT_KEYS, *entry] if k in entry and k != "bbox"}
                            for entry in comp["elements"] if isinstance(entry, dict)]
    return json.dumps(caption, ensure_ascii=False, separators=(",", ":"))
