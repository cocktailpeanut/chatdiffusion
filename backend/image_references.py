"""Bind natural-language image numbers to files before the editor moves the canvas."""

import json
import re
from dataclasses import dataclass


ORDINALS = "first second third fourth fifth sixth seventh eighth ninth tenth eleventh twelfth".split()
POSITION = "|".join(ORDINALS) + r"|last|latest|original|previous|current|newest|\d{1,4}(?:st|nd|rd|th)"
KIND = r"image|photo|picture|reference|upload|attachment|version|render"
# A single boundary for all reference parsing. Apostrophes in words are not quotes.
LITERAL = re.compile(r'''(
      "(?:\\.|[^"\\])*" | “[^”]*” | «[^»]*» | \x60[^\x60]*\x60
    | ‘(?:’(?=\w)|[^’])*’
    | (?<!\w)'(?:\\.|'(?=\w)|[^'\\])*'(?!\w)
)''', re.VERBOSE)
JOIN = r"(?:\s*,\s*(?:(?:and|or)\s+)?|\s+(?:and|or|vs\.?)\s+)"
NUMBER_GROUP = re.compile(rf"\b({KIND})s\s+(#?\d{{1,4}}(?:{JOIN}#?\d{{1,4}})+)\b", re.I)
POSITION_GROUP = re.compile(
    rf"\b((?:{POSITION})(?:{JOIN}(?:the\s+)?(?:{POSITION}))+)\s+({KIND})s\b", re.I)
MENTION = re.compile(
    rf"\b(?:the\s+)?(?P<pos>{POSITION})\s+(?:(?P<scope>uploaded|generated)\s+)?"
    rf"(?P<noun>{KIND}|one)\b|\b(?P<kind>{KIND})\s*(?:number\s*|#\s*)?(?P<number>\d{{1,4}})\b"
    r"|(?<!\w)#(?P<hash>\d{1,2})\b", re.I)
NUMBERED = re.compile(r"\b((?:image|photo|picture|reference)\s*#?\s*)(\d{1,4})\b", re.I)
IDEAS = re.compile(r"(?m)^[ \t]*(\d+)[.)][ \t]+")
TRANSFER = re.compile(r"\b(?:from|using|like|based on|match|copy|bring back|borrow|apply|style of|colors? of|use)\b", re.I)
PLACEMENT = re.compile(r"^(?:please )?(?:put|place|insert|move|paste|add)\b.+?\b(?:in|into|on|onto|to|inside)\b", re.I)


class Unavailable(ValueError):
    """The user named an image that cannot be supplied on this branch."""


def instructions(text):
    """Hide lettering from decisions while retaining indices into the original text."""
    return LITERAL.sub(lambda match: '"' + " " * (len(match[0]) - 2) + '"', text)


def rewrite_instructions(text, transform):
    parts = LITERAL.split(text)
    parts[::2] = [transform(part) for part in parts[::2]]
    return "".join(parts)


def renumber(text, before, after):
    """Keep the text and the files in sync across filtering and canvas selection."""
    mapping = dict(zip(before, after))
    def replace(match):
        if int(match[2]) not in mapping:
            return match[0]
        return match[1] + str(mapping[int(match[2])])
    return rewrite_instructions(text, lambda part: NUMBERED.sub(replace, expand_groups(part)))


def choice_number(text, count):
    """Accept the same natural positions for an image picker and an idea list."""
    text = text.strip().rstrip(".!").lower()
    numeric = re.fullmatch(r"(?:(?:image|photo|picture|option|idea)\s*)?#?(\d{1,4})", text)
    if numeric:
        return int(numeric[1])
    ordinal = re.fullmatch(rf"(?:the )?({POSITION})(?: (?:one|image|photo|picture|option|idea))?", text)
    if ordinal:
        pos = ordinal[1]
        if pos in ORDINALS:
            return ORDINALS.index(pos) + 1
        if pos == "last":
            return count
        if pos[0].isdigit():
            return int(pos[:-2])
    return None


def names_image(text):
    return any((m["kind"] or m["noun"] or "").lower() not in ("", "one", "render")
               for m in MENTION.finditer(text))


def idea_number(message, history):
    """Explicit photo nouns take precedence over a preceding list of ideas."""
    if len(history) < 2:
        return None
    headings = IDEAS.findall(instructions(history[-1][1]))
    if len(headings) < 2:
        return None
    # Only parse a selection from a numbered list. Whether to act is Qwen's decision.
    text = expand_groups(instructions(message))
    if names_image(text):
        return None
    matches = re.findall(rf"\b(?:idea|option|concept)\s*#?\d+\b|(?<!\w)#\d{{1,2}}\b|"
                         rf"\b(?:{POSITION})\s+(?:one|idea|option)\b", text, re.I)
    if len(matches) == 1:
        return choice_number(re.sub("^concept", "idea", matches[0], flags=re.I), len(headings))
    text = re.sub(r"^(?:render|generate|draw|make)\s+", "", text.strip(), flags=re.I)
    return choice_number(text, len(headings))


@dataclass
class Selection:
    text: str
    files: list
    labels: list

    def compact(self, text=None):
        return renumber(self.text if text is None else text, self.labels, range(1, len(self.files) + 1))


def expand_groups(text):
    """Expand 'images 1, 3 and 5' or 'first and last photos' in unquoted text."""
    def numbered(match):
        return re.sub(r"#?(\d+)", lambda n: f"{match[1]} {n[1]}", match[2])

    def positioned(match):
        return re.sub(rf"\b(?:{POSITION})\b", lambda pos: f"{pos[0]} {match[2]}", match[1], flags=re.I)

    return NUMBER_GROUP.sub(numbered, POSITION_GROUP.sub(positioned, text))


def bind(req, action):
    """A current batch uses the composer's badges. Otherwise count in conversation order."""
    if req["pinned"]:
        return None
    fresh, base = req["attachments"], req["active"]
    visible = ([base] if base else []) + fresh
    timeline = req["timeline"] + fresh
    if not timeline or idea_number(req["message"], req["previous"]) is not None:
        return None
    text = rewrite_instructions(req["message"], expand_groups)
    ideas = req["previous"] and IDEAS.search(instructions(req["previous"][-1][1]))
    explicit_image = names_image(instructions(text))
    selected = {}

    def add(name, number):
        if name not in selected:
            if number in selected.values():
                number = max(selected.values()) + 1
            selected[name] = number
        return selected[name]

    def replace(match):
        noun = (match["noun"] or match["kind"] or "").lower()
        # A hash can be a bib number or a color. Only mix shorthand with
        # explicit image numbers, or use it inside an active image picker.
        if match["hash"] and not explicit_image:
            return match[0]
        if noun in ("one", "render") and ideas and not explicit_image:
            return match[0]
        pos = (match["pos"] or "").lower()
        scope = (match["scope"] or "").lower()
        pool = visible if fresh else timeline
        if noun in ("upload", "attachment") or scope == "uploaded":
            pool = req["upload_order"] + fresh
        elif noun in ("version", "render") or scope == "generated":
            pool = req["render_order"]
        elif pos in ("original", "previous"):
            pool = timeline
        if pos in ORDINALS:
            number = ORDINALS.index(pos) + 1
        elif pos in ("last", "latest", "newest"):
            number = len(pool)
        elif pos == "current":
            number = pool.index(base) + 1 if base in pool else len(pool)
        elif pos == "previous":
            number = len(pool) - 1
        elif pos == "original":
            number = 1
        else:
            number = int(pos[:-2] if pos else match["number"] or match["hash"])
        if not 1 <= number <= len(pool) or not pool[number - 1]:
            raise Unavailable(f"I can’t find {match[0]} in this branch. Which image did you mean? "
                              "You can also attach it again.")
        return "image " + str(add(pool[number - 1], number))

    text = rewrite_instructions(text, lambda part: MENTION.sub(replace, part))
    if not selected:
        return None
    # One named donor often implies a target ("give it the hat from image 2").
    # Separate it from a single-image instruction ("remove the hat from image 2").
    direction = instructions(text)
    if len(selected) == 1 and action == "edit" and TRANSFER.search(direction) and not re.match(
            r"^(?:please )?(?:remove|erase|delete|crop|cut out|extract)\b", direction, re.I):
        if fresh and not any(f in selected for f in fresh):
            for i, name in enumerate(fresh, 2 if base else 1):
                add(name, i)
            if len(fresh) == 1 and PLACEMENT.search(direction) and re.search(r"\bfrom image \d+\b", direction, re.I):
                text += f" The destination is image {selected[fresh[0]]}."
        elif base and base not in selected:
            add(base, 1)
        elif fresh and base in selected and len(fresh) == 1:
            add(fresh[0], 2)
    if len(selected) > 50:
        raise Unavailable("Select at most 50 images, including the canvas.")
    files = sorted(selected, key=selected.get)
    return Selection(text, files, [selected[f] for f in files])


def global_style(text, count, matched_style=None):
    """Only change how full-scene, multi-source art transfers are rendered."""
    if count < 3 or not re.search(r"\bstyle\b", text, re.I):
        return None
    if LITERAL.search(text) or re.search(r"\b(?:only (?:on|the)|except|unchanged|identical|don't|do not|hair|clothing|outfit|"
                 r"fashion|font|lettering|typography|logo|text|photorealistic|photographic|photo style)\b", text, re.I):
        return None
    match = re.search(r"\bstyle (?:of|from|in) image (\d{1,4})\b|\bimage (\d{1,4}) (?:as|for) "
                      r"(?:the |a )?(?:art |drawing |visual )?style\b", text, re.I)
    source = int(match[1] or match[2]) if match else matched_style
    return source if source and 1 < source <= count else None


ART_BRIEF = """You write a single image brief. Use the specified style reference exclusively to decide the visual medium, palette, shapes, linework, shadows and texture of the entire output. The other images supply subjects and location only. Translate the subject and setting into that medium, leaving out any unrelated people, objects and text from the style reference. Describe the finished artwork directly and concretely, without referring to numbers, sources or the original images. Respond with three lines in this exact format:
STYLE|The art style, medium, linework, palette, lighting and texture, without naming any objects
SCENE|One sentence describing the whole scene, beginning with the art style and medium
DETAILS|The main subject with distinctive features and wardrobe, pose, placement and the setting in the same art style"""


def art_caption(ask, instruction, style_number, pictures):
    """Describe the final artwork together, before the renderer sees the references."""
    response = ask(ART_BRIEF, f"Style reference: Image {style_number}. {instruction}", images=pictures, limit=270)
    parts = {k: v.strip() for line in response.splitlines() for k, sep, v in [line.partition("|")] if sep}
    if not all(parts.get(key) for key in ("STYLE", "SCENE", "DETAILS")):
        return None
    style, scene, detail = parts["STYLE"], parts["SCENE"], parts["DETAILS"]
    role = ("character_reference:character_move" if re.search(
        r"\b(?:woman|man|person|girl|boy|character|people|lady|guy)\b", instruction, re.I)
            else "object_reference:object_move")
    caption = {
        "high_level_instruction": f"Create a new artwork in the exact style of image {style_number}. {scene}",
        "content_change_instructions": [{"type": "style_transfer", "desc": style},
                                        {"type": role, "desc": detail}],
        "content_that_stay_the_same": [],
        "style_change_instructions": [{"type": "style_transfer",
                                       "desc": f"Use the art style of image {style_number} for the entire picture. {style}"}],
        "style_that_stay_the_same": [],
    }
    return json.dumps({"instruction_caption": caption}, ensure_ascii=False, separators=(",", ":"))
