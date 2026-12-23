"""One conversation branch: what is on it, what the latest message asks for, and the reply or render plan.

Every message is handled the same way.
1. The saved branch is read: the turns, the pictures, and which picture is current. These are facts.
2. The model is given the thread as it happened and two actions it may call (THREAD): make a new
   image, or change an earlier one. It answers in words or calls one action, naming the pictures by
   their ids and writing the request. A chosen mode, an open picture, a marked area or an attachment
   is the user's own statement. It is used as a fact and is not left to the model.
3. Words: the model writes the reply. A picture: one yes/no question (ALONE) decides whether the
   image model gets the user's message as typed or the request the model wrote.
No model answer is repaired or reinterpreted. One the app cannot use is shown to the user as such.
"""

import json
import time
from pathlib import Path

from library import ID, PHOTO, load, uploads, visual_index


MODES = ("auto", "chat", "generate", "edit")
RECENT_TURNS = 12
MAX_PICTURES = 50
# Replies the app wrote itself. The model never said them, so they are not shown to it as dialogue.
NOTICES = ("unclear", "unavailable")
STAGES = [{"id": "loading_model", "label": "Starting Qwen"},
          {"id": "load_encoder", "label": "Loading Qwen"},
          {"id": "intent", "label": "Reading conversation"},
          {"id": "references", "label": "Looking at images"},
          {"id": "resolve", "label": "Preparing prompt"},
          {"id": "thinking", "label": "Thinking locally"},
          {"id": "reply", "label": "Writing reply"}]


class Unavailable(ValueError):
    """The turn cannot continue as asked. The message is the reply the user sees."""


def stages(level):
    unused = "reply" if level == "thinking" else "thinking"
    return [stage for stage in STAGES if stage["id"] != unused]


def ancestors(directory, parent, *, text_limit=None):
    """Follow the active conversation. Old instructions stay in chat, outside the renderer."""
    seen = set()
    while isinstance(parent, str) and ID.fullmatch(parent) and parent not in seen:
        seen.add(parent)
        item = load(directory, parent)
        if not item:
            break
        yield item
        parent = (item.get("meta") or {}).get("parent")
        if text_limit is not None:
            if item.get("action") != "branch" and text_limit:
                text_limit -= 1
            if not text_limit:
                parent = visual_index(directory).nearest(parent)


def branch_meta(directory, source, side="assistant", origin=None):
    """Anchor a new chat at a saved reply or just before a prompt to revise."""
    if side not in ("assistant", "user"):
        raise ValueError("Choose the user message or the assistant reply.")
    item = next(ancestors(directory, source), None)
    if not item or not ((item.get("action") == "chat" and item.get("reply")) or
                        (item.get("image") and (Path(directory) / (source + ".png")).is_file())):
        raise ValueError("Choose a completed message to branch from.")
    parent = source if side == "assistant" else (item.get("meta") or {}).get("parent")
    if origin is not None and (not isinstance(origin, str) or not ID.fullmatch(origin)):
        raise ValueError("Invalid source conversation.")
    return dict(source=source, side=side, parent=parent, origin=origin)


def branch_parent(directory, parent):
    """Only a branch boundary can redirect a saved image's normal continuation."""
    if parent and (next(ancestors(directory, parent), None) or {}).get("action") == "branch":
        return parent
    return None


def context(directory, job):
    """Read the branch this message continues. Everything returned is saved fact."""
    root = Path(directory)
    parent = job["meta"].get("parent")
    turns, batches, uncached_text = [], [], []
    current = newest_uploads = None
    missing_canvas = False
    remaining = 14000
    # The picture the user pointed at by hand for this message. Open in the editor is one way.
    pointed, first = job.get("pinned"), True

    def valid(name):
        return isinstance(name, str) and PHOTO.fullmatch(name) and (root / name).is_file()

    for item in ancestors(root, parent, text_limit=RECENT_TURNS):
        meta = item.get("meta") or {}
        # A branch is a link, never a chat turn. A revised first prompt
        # deliberately starts with an empty history.
        if item.get("action") == "branch":
            if first and not pointed and meta.get("side") == "assistant" and valid(f"{meta.get('source')}.png"):
                # Branch was clicked on that picture, and this is the first message sent under it.
                pointed = meta["source"] + ".png"
            parent, first = meta.get("parent"), False
            continue
        first = False
        i = len(batches)
        attached = uploads(item, lambda key: (root / (key + ".json")).is_file())
        if i >= RECENT_TURNS and not attached and not item.get("image"):
            uncached_text.append((item["id"], meta.get("parent")))
            continue
        # Preserve slots for missing files. Deleting image 2 must not turn 3 into 2.
        slots = [name if valid(name) else None for name in attached]
        image = item["id"] + ".png" if item.get("image") else None
        if image and not valid(image):
            if not current:
                missing_canvas = True
            image = None
        batches.append((attached, slots, bool(item.get("image")), image))
        if not current and not missing_canvas:
            batch = [name for name in slots if name]
            if image:
                current = image
            elif batch:
                newest_uploads = newest_uploads or batch
                # Uploads numbered from 2 were shown beside an existing picture. Keep looking for it.
                if meta.get("first_number", 1) == 1:
                    current = batch[0]
        if remaining > 0 and i < RECENT_TURNS:
            said = str(meta.get("message", ""))[:2000]
            # A picture made by a button (Upscale, Expand) has no message from the user. The label the
            # app saved for it describes the action, so it appears only as what the app did.
            turn = dict(user=None if meta.get("command") else said, uploads=slots, image=image)
            if image:
                prompt = meta.get("render_prompt") or (item.get("caption") or {}).get("high_level_description") or said
                changed = item.get("action") in ("edit", "upscale") and item.get("edit_method") != "compose"
                base = item.get("init_image") if changed else None
                used = [item.get("init_image"), *(item.get("reference_images") or [])]
                turn.update(prompt=str(prompt)[:800], base=base, refs=[name for name in used if valid(name) and name != base])
            else:
                turn["reply"] = str(item.get("reply") or "")[:min(remaining, 4500)]
                if not turn["reply"] or item.get("decision") in NOTICES:
                    # A turn that left no reply, or only a notice from the app, is not part of the
                    # dialogue. Its pictures still count.
                    continue
            turns.insert(0, turn)
            remaining -= len(turn["user"] or "") + len(turn["prompt"] if image else turn["reply"])
    if uncached_text:
        visual_index(root).backfill(uncached_text)
    if parent and not batches:
        raise ValueError("The previous turn did not finish. Select a completed turn and try again.")
    timeline, seen = [], set()
    for attached, slots, rendered, image in reversed(batches):
        for name, slot in zip(attached, slots):
            if isinstance(name, str) and name not in seen:
                seen.add(name)
                timeline.append(slot)
        if rendered:
            timeline.append(image)
    return {"operation": "talk", "directory": str(root), "turns": turns, "previous": dialogue(turns),
            "message": job["instruction"], "mode": job["mode"], "seed": job["seed"],
            "effort": job.get("effort", "auto"),
            "attachments": job["meta"]["attachments"], "pinned": job.get("pinned"), "pointed": pointed,
            "region": job.get("selection") is not None,
            "active": None if missing_canvas else current or (newest_uploads or [None])[0],
            "timeline": timeline}


def dialogue(turns):
    """The saved turns as chat messages for the reply writer."""
    messages = []
    for turn in turns:
        if turn["user"] is not None:
            messages.append(["user", turn["user"]])
        messages.append(["image", turn["prompt"]] if turn["image"] else ["assistant", turn["reply"]])
    return messages


def read_images(directory, names):
    if not names:
        return []
    import numpy as np
    import torch
    from PIL import Image
    images = []
    # Bound aggregate visual tokens, even for a full set of attachments.
    edge = max(128, min(640, int(1152 / max(1, len(names)) ** 0.5)))
    for name in names:
        if not PHOTO.fullmatch(name):
            raise ValueError("Invalid attachment.")
        with Image.open(Path(directory) / name) as image:
            image.thumbnail((edge, edge), Image.Resampling.LANCZOS)
            images.append(torch.from_numpy(np.array(image.convert("RGB"), dtype=np.float32)).div_(255.0)[None])
    return images


def decoder(clip, seed, *, deliberate=False, heartbeat=None):
    from thinking import answer_ids
    # The MLX model reports its own tokens. ComfyUI reports them through a shared hook.
    stream_generated_tokens = getattr(clip, "stream_generated_tokens", None)
    if stream_generated_tokens is None:
        from comfy.text_encoders.token_stream import stream_generated_tokens

    def ask(system, message, *, history=(), images=(), limit=256, stream=None, on_tokens=None, labels=None):
        def turn(role, text):
            if role == "image":
                # A render is input context, never an example assistant reply.
                role, text = "user", "Earlier image prompt: " + text
            # A saved message cannot supply a chat delimiter or image placeholder.
            return f"<|im_start|>{role}\n{text.replace('<|', '< |')}<|im_end|>\n"

        prompt = turn("system", system) + "".join(turn(role, body) for role, body in history)
        if images:
            prompt += "<|im_start|>user\n"
            for i in labels or range(1, len(images) + 1):
                prompt += f"Image {i}: <|vision_start|><|image_pad|><|vision_end|>\n"
            prompt += message.replace("<|", "< |") + "<|im_end|>\n"
        else:
            prompt += turn("user", message)
        prefix = "<|im_start|>assistant\n" + ("<think>\n" if deliberate else "")
        return complete(prompt + prefix, images, limit=limit, stream=stream, on_tokens=on_tokens)

    def complete(prompt, images=(), *, limit=256, stream=None, on_tokens=None):
        """Continue a prompt that is already in the model's chat format."""
        tokens = clip.tokenize(prompt, images=list(images), skip_template=True)
        last = 0

        def preview(ids):
            nonlocal last
            if deliberate:
                if heartbeat and len(ids) % 32 == 0:
                    heartbeat(len(ids))
                ids = answer_ids(ids)
                if not ids:
                    return
            if on_tokens:
                on_tokens(ids)
            if stream and time.monotonic() - last >= 0.12:
                last = time.monotonic()
                stream(clip.decode(ids).rstrip("�").strip())

        with stream_generated_tokens(preview):
            ids = clip.generate(tokens, do_sample=bool(stream), temperature=0.65, top_k=20,
                                top_p=0.85, max_length=limit + (2048 if deliberate else 0), seed=seed)
        if deliberate:
            ids = answer_ids(ids)
            if not ids:
                raise ValueError("Thinking reached its limit before answering. Try a shorter request or use Auto.")
        return clip.decode(ids).strip()

    ask.complete = complete
    return ask


# ---- the thread and the two actions ------------------------------------------------------------

SYSTEM = "You are ChatDiffusion, an assistant that chats with the user and can make and change images."
TOOLS = [
    {"type": "function", "function": {"name": "generate_image", "description": "Make a new image.", "parameters": {"type": "object", "properties": {
        "prompt": {"type": "string", "description": "What the image shows."},
        "reference_images": {"type": "array", "items": {"type": "string"}, "description": "Ids of earlier images to build it from, if any."}}, "required": ["prompt"]}}},
    {"type": "function", "function": {"name": "edit_image", "description": "Change an earlier image.", "parameters": {"type": "object", "properties": {
        "image": {"type": "string", "description": "Id of the image to change."},
        "prompt": {"type": "string", "description": "The change to make."},
        "reference_images": {"type": "array", "items": {"type": "string"}, "description": "Ids of other images to take something from, if any."}}, "required": ["image", "prompt"]}}},
]
# The wording around the two actions is the model's own chat template for tools, unchanged.
THREAD = ("<|im_start|>system\n" + SYSTEM + "\n\n# Tools\n\nYou may call one or more functions to assist with the user query.\n\n"
          "You are provided with function signatures within <tools></tools> XML tags:\n<tools>" + "".join("\n" + json.dumps(tool) for tool in TOOLS)
          + "\n</tools>\n\nFor each function call, return a json object with function name and arguments within <tool_call></tool_call> XML tags:\n"
          "<tool_call>\n{\"name\": <function-name>, \"arguments\": <args-json-object>}\n</tool_call><|im_end|>\n")
PICTURE = "<|vision_start|><|image_pad|><|vision_end|>"
ACTIONS = {"generate_image": "generate", "edit_image": "edit"}
# The token the model starts an action with.
CALL = "<tool_call>"
# The longest action the model may write. It writes a long prompt out in full, so a prompt has to fit too.
ACTION_TOKENS = 2048


def current_picture(req):
    return req["pinned"] or req["active"] or next(iter(req["attachments"]), None)


def pictures(req):
    """The pictures the model may name: everything on the branch, the open picture and this message's attachments."""
    names = [*req["timeline"], req["pinned"], *req["attachments"]]
    return list(dict.fromkeys(filter(None, names)))[-MAX_PICTURES:]


def thread(req, turns, message, attachments):
    """The conversation as it happened, in the model's chat format. An upload is shown where it was
    sent, under its id. A picture the app made is the action that made it and the id it returned.
    Returns the text and the picture files it shows, in order."""
    shown = []

    def clean(text):
        # A saved message cannot supply a chat delimiter or image placeholder.
        return text.replace("<|", "< |")

    def upload(name):
        shown.append(name)
        return "\n" + json.dumps({"image": name[:-4]}) + "\n" + PICTURE

    text = THREAD
    for turn in turns:
        if turn["user"] is not None:
            text += f"<|im_start|>user\n{clean(turn['user'])}" + "".join(upload(name) for name in turn["uploads"] if name) + "<|im_end|>\n"
        if not turn["image"]:
            text += f"<|im_start|>assistant\n{clean(turn['reply'])}<|im_end|>\n"
            continue
        name, args = "generate_image", {"prompt": turn["prompt"]}
        if turn["base"]:
            name, args = "edit_image", {"image": turn["base"][:-4], "prompt": turn["prompt"]}
        if turn["refs"]:
            args["reference_images"] = [ref[:-4] for ref in turn["refs"]]
        call = json.dumps({"name": name, "arguments": args}, ensure_ascii=False)
        text += (f"<|im_start|>assistant\n<tool_call>\n{clean(call)}\n</tool_call><|im_end|>\n"
                 "<|im_start|>user\n<tool_response>\n" + json.dumps({"image": turn["image"][:-4]}) + "\n</tool_response><|im_end|>\n")
    last = clean(message) + "".join(upload(name) for name in attachments)
    if req["pointed"]:
        # Which picture the user opened is a fact the conversation does not hold, so the app states it.
        last = json.dumps({"open_image": req["pointed"][:-4]}) + "\n" + last
    return text + f"<|im_start|>user\n{last}<|im_end|>\n<|im_start|>assistant\n", shown


def facts(req):
    """What the user set by hand for this message: the action, and the picture to change.
    Either can be None, which leaves it to the model."""
    mode, pointed = req["mode"], req["pointed"]
    if mode == "auto":
        # A marked area belongs to the open picture, so the message changes that picture.
        return ("edit" if req.get("region") else None), pointed
    return mode, pointed if mode == "edit" else None


def plan(ask, req, turns, message, attachments, action=None, target=None):
    """Ask the model what the message calls for. Returns None for a reply in words, or
    (action, picture ids, the request it wrote). A fact from the user starts the answer for it."""
    text, shown = thread(req, turns, message, attachments)
    images = read_images(req["directory"], shown)
    opening = CALL
    if action:
        opening += '\n{"name": "%s_image", "arguments": {' % action
        if action == "edit" and target:
            opening += '"image": "%s", ' % target[:-4]
    elif ask.complete(text, images, limit=1) != CALL:
        # The first token tells an action from words. The words themselves are write_reply's to write.
        return None
    length = 0

    def count(ids):
        nonlocal length
        length = len(ids)

    raw = opening + ask.complete(text + opening, images, limit=ACTION_TOKENS, on_tokens=count)
    try:
        call = json.loads(raw[len(CALL):].split("</tool_call>")[0])
        args = call["arguments"]
        kind = ACTIONS[call["name"]]
        ids = ([args["image"]] if kind == "edit" else []) + list(args.get("reference_images") or [])
        written = args["prompt"]
        if not isinstance(written, str) or not all(isinstance(i, str) for i in ids):
            raise TypeError
    except (ValueError, KeyError, TypeError) as exc:
        if length >= ACTION_TOKENS:
            raise Unavailable("The prompt for this picture got too long, so I had to stop before it was finished. "
                              "Could you ask again with a shorter prompt?") from exc
        raise Unavailable("I couldn't work out what to do with that. Could you say it another way? "
                          f"(The reader answered: {raw[:120]})") from exc
    return kind, ids, written.strip()


# ---- the request for the image model ----------------------------------------------------------

ALONE = """An image model will be given the message below and the listed pictures, and nothing else. Answer with ONE word:

YES = the message by itself says what to make or change.
NO = it does not, because it only agrees or refers to something that is neither in the message nor in the listed pictures (for example "do it", "yes please", "the second one", "same but blue", or a picture number that is not listed)."""


def request(req, ask, phase, action, count, written):
    """The user's message as typed when it stands alone. Otherwise the request the model wrote."""
    phase("resolve")
    rows = [f"image {n} ({'the picture to change' if action == 'edit' and n == 1 else 'a picture to use'})"
            for n in range(1, count + 1)]
    job = "Job: change image 1." if action == "edit" else "Job: make a new picture."
    brief = "The image model will receive:\n" + ("\n".join(rows) or "no pictures") + f"\n{job}"
    raw = ask(ALONE, f"{brief}\n\nMessage: {req['message']}\n\nDecision:", limit=4).strip()
    word = raw.split()[0].upper().strip(":.") if raw else ""
    if word == "YES":
        return req["message"]
    if word != "NO":
        raise Unavailable("I couldn't tell whether that request is complete. Could you say it another way? "
                          f"(The reader answered: {raw[:60] or 'nothing'})")
    if not written:
        raise Unavailable("I couldn't put that request into words for the image model. Please describe the picture in full.")
    return written


# ---- the reply in words -----------------------------------------------------------------------

CHAT = """You are ChatDiffusion, a local assistant that can see pictures, write and discuss ideas. Answer the user's actual question naturally and concisely, in their language. You have no web access. Describe pictures from what is visible in them: a picture the app made can differ from what was asked for. For creative ideas give a short numbered list of distinct, concrete options. When asked for an image prompt, return the finished prompt itself. This reply is words only. It does not make or change any picture, so never say that it did. The app makes or changes pictures when the user asks for that."""


def write_reply(req, ask, phase, stream, names, writer=None):
    shown = []
    if names:
        phase("references")
        shown = read_images(req["directory"], names)
    phase("thinking" if writer else "reply")
    system = CHAT
    if req.get("effort") == "fast":
        system += " Be concise. Give the answer directly unless the user requests detail."
    text = (writer or ask)(system, req["message"], history=req["previous"], images=shown,
                           limit=1024, stream=stream)
    if not text:
        raise ValueError("Qwen returned an empty reply.")
    result = dict(action="chat", reply=text)
    if writer:
        result["engine"] = "qwen3-vl-thinking"
    return result


# ---- one turn ---------------------------------------------------------------------------------

def respond(clip, req, phase, stream, *, writer=None):
    ask = decoder(clip, req["seed"])
    phase("intent")
    known = pictures(req)
    try:
        action, target = facts(req)
        if action == "edit" and not known:
            raise Unavailable("There is no picture to change yet. Attach one, or tell me what to draw.")
        called = None if action == "chat" else plan(ask, req, req["turns"], req["message"], req["attachments"], action, target)
        if called is None:
            # A reply in words looks at the current picture and anything attached.
            names = list(dict.fromkeys(filter(None, [current_picture(req), *req["attachments"]])))
            return dict(write_reply(req, ask, phase, stream, names, writer), decision="words")
        action, ids, written = called
        names = [i + ".png" for i in ids]
        if target:
            # The picture the user pointed at is the one changed. Only this message's attachments come along.
            action, names = "edit", [target]
        elif action == "edit" and names[0] not in known:
            # The page offers the pictures to pick from, and a pick sends this same message again.
            return dict(action="chat", decision="unclear", reply="Which picture should I change? Pick one below, or describe it.")
        # A picture attached to this message always comes along.
        names = list(dict.fromkeys([*names, *req["attachments"]]))
        if not set(known).issuperset(names):
            raise Unavailable("I couldn't tell which pictures that request uses. Could you attach them or describe them?")
        return dict(action=action, decision="change" if action == "edit" else "new", images=names,
                    instruction=request(req, ask, phase, action, len(names), written))
    except Unavailable as exc:
        return dict(action="chat", decision="unavailable", reply=str(exc))
