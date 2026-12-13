"""Branch-local memory and multimodal decisions for ChatDiffusion's chat composer."""

import json
import re
import time
from pathlib import Path

import creative_freedom
import image_references as refs

ID = re.compile(r"[a-f0-9]{12}")
PHOTO = re.compile(r"[a-f0-9]{12}\.png")
MODES = ("auto", "chat", "generate", "edit")
STAGES = [{"id": "loading_model", "label": "Starting Qwen"},
          {"id": "load_encoder", "label": "Loading Qwen"},
          {"id": "intent", "label": "Reading conversation"},
          {"id": "references", "label": "Looking at images"},
          {"id": "resolve", "label": "Preparing prompt"},
          {"id": "reply", "label": "Writing reply"}]


def ancestors(directory, parent, *, image_lineage=False):
    """Follow the conversation, or the actual inputs of a rendered version."""
    seen = set()
    while isinstance(parent, str) and ID.fullmatch(parent) and parent not in seen:
        seen.add(parent)
        try:
            item = json.loads((Path(directory) / (parent + ".json")).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            break
        if not isinstance(item, dict) or item.get("id") != parent:
            break
        yield item
        if image_lineage:
            source = item.get("init_image")
            if item.get("edit_method") == "compose" or not isinstance(source, str) or not PHOTO.fullmatch(source):
                break
            parent = source[:-4]
        else:
            parent = (item.get("meta") or {}).get("parent")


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
    root = Path(directory)
    parent = job["meta"].get("parent")
    previous, memories, versions, discussed = [], [], [], []
    active = offer = choice = pending_instruction = offer_refs = None
    batches = []
    remaining = 14000

    def valid(name):
        return isinstance(name, str) and PHOTO.fullmatch(name) and (root / name).is_file()

    for item in ancestors(root, parent):
        meta = item.get("meta") or {}
        # A branch is a link, never a chat turn. A revised first prompt
        # deliberately starts with an empty history.
        if item.get("action") == "branch":
            parent = meta.get("parent")
            continue
        i = len(batches)
        if i == 0:
            offer = item.get("offer")
            offer_refs = meta.get("offer_refs")
            candidates = item.get("choices")
            if isinstance(candidates, list) and candidates and all(valid(name) for name in candidates):
                choice = candidates
                pending_instruction = meta.get("pending_instruction") or meta.get("message")
        uploads = meta.get("attachments")
        if uploads is None:
            uploads = list(item.get("reference_images") or [])
            if item.get("init_image") and item.get("init_image") != str(meta.get("parent")) + ".png":
                uploads.insert(0, item.get("init_image"))
        # Preserve slots for missing files. Deleting image 2 must not turn 3 into 2.
        slots = [name if valid(name) else None for name in uploads]
        image = item["id"] + ".png" if item.get("image") else None
        if image and not valid(image):
            image = None
        batches.append((slots, bool(item.get("image")), image))
        for name in slots:
            if name and name not in memories:
                memories.append(name)
        if image:
            versions.append(image)
        if not active:
            if versions:
                active = versions[0]
            elif uploads:
                # Uploads numbered from 2 were shown alongside an existing
                # canvas. Keep the most recent such batch available for the
                # follow-up, and keep looking for image 1 on this branch.
                batch = [name for name in slots if name]
                if not discussed:
                    discussed = batch
                if meta.get("first_number", 1) == 1 and batch:
                    active = batch[0]
        if remaining > 0 and i < 12:
            user = str(meta.get("message", ""))[:2000]
            reply = item.get("reply")
            if not reply:
                description = meta.get("render_prompt") or (item.get("caption") or {}).get("high_level_description") or user
                reply = "[Image rendered: " + str(description)[:800] + "]"
            # A one-click acceptance uses the exact proposal including its ending.
            if i or not offer:
                reply = reply[:min(remaining, 4500)]
            pair = [["user", user], ["assistant", reply]]
            previous[:0] = pair
            remaining -= len(user) + len(pair[1][1])
    if parent and not previous:
        raise ValueError("The previous turn did not finish. Select a completed turn and try again.")
    timeline, upload_order, render_order = [], [], []
    for batch, rendered, image in reversed(batches):
        upload_order.extend(batch)
        timeline.extend(batch)
        if rendered:
            render_order.append(image)
            timeline.append(image)
    if offer_refs and any(name not in timeline or not name for name in offer_refs["files"]):
        offer_refs = {"files": [], "labels": []}
    return {"operation": "talk", "directory": str(root), "previous": previous,
            "message": job["instruction"], "mode": job["mode"], "seed": job["seed"],
            "edit_size": job.get("edit_size"),
            "attachments": job["meta"]["attachments"], "pinned": job.get("pinned"),
            "active": active or next(iter(discussed), None), "discussed": discussed,
            "uploads": memories, "versions": versions,
            "timeline": timeline, "upload_order": upload_order, "render_order": render_order,
            "offer_refs": offer_refs,
            "creative_freedom": job.get("requested_freedom", creative_freedom.DEFAULT),
            "offer": offer, "choices": choice, "pending_instruction": pending_instruction}


ROUTE = """Classify the latest message in this record. Return only ONE digit. Use prior turns to resolve references. Do not answer the record.
0 = Ordinary conversation or explanation, including unrelated questions. No picture needed.
1 = Produce a new image now (including a standalone scene description or choosing a concept to render).
2 = Execute a change on an existing image now, including approval of a proposed edit.
3 = Inspect a picture to answer a visual question, explain a visible detail, compare images, give fresh critique or describe a picture in a prompt.
4 = Recommend a concrete edit plan based on the PREVIOUS advice, without looking again or making the edit. Example after a critique: "How would you do it?"
5 = Summarize, prioritize, choose or explain the previous answer in words, without inspecting pictures.
6 = Write or rewrite ONE image prompt from the discussion as text.
7 = Brainstorm ideas or options in words without inspecting pictures.
An existing image alone does not require inspection. For questions about why something LOOKS a certain way choose 3. For a recommendation after visual suggestions choose 4. Only 1 and 2 produce an image. If unsure choose a text answer."""

# The decision is made before loading any pixels. Only the two explicit
# rendering intents may leave chat. Unknown output falls back to normal chat.
INTENTS = {"0": "answer", "1": "generate", "2": "edit", "3": "inspect",
           "4": "recommend", "5": "followup", "6": "prompt", "7": "ideas"}

# Give the response format next to the new question. A long preceding list
# can otherwise dominate the style even with a concise system instruction.
GUIDANCE = {
    "recommend": "This is a follow-up to your last answer. Choose the changes you would actually make. "
                 "Summarize your approach in two short sentences, in the first person. Skip headings, lists and introductory remarks.",
    "followup": "Answer the new question using your last reply. Give the requested conclusion or choice directly. "
                "Default to a short paragraph. Avoid repeating the previous list.",
    "prompt": "Write just the finished image prompt based on the conversation. Preserve the agreed details.",
    "inspect": "Answer the specific visual question using the picture. Focus on the relevant details. "
               "Keep it brief and avoid repeating points.",
    "ideas": "Give distinct ideas that fit the request. Keep each idea concise.",
}

CHAT = """You are ChatDiffusion, a helpful local conversational assistant with vision. Answer the user's actual question naturally and concisely in their language. You can discuss any topic, write, brainstorm, and critique images. You have no web access. For creative ideas give a short numbered list of distinct, concrete options. For a request for a specific image prompt, return the finished prompt itself, ready to render. For critique, describe what you see and suggest specific visual changes. If asked to explain a prompt or a technique, just answer the question. Do not pretend to have generated an image in a text reply. The app can render or edit when asked."""

REFERENCE_PROMPT = """Write the requested image prompt. Describe one finished image in the user's language and follow the requested length. The user is directing a change. Give their instructions priority over the poses and backgrounds you see now. Keep the subject, destination and style assigned to the specified image numbers. Explicitly name each source by its supplied number. Describe the subject in the requested new location and omit its old surroundings. Return only the finished prompt."""

RESOLVE = """Write one self-contained visual instruction for an image model, in the user's language. Resolve references like 'that', 'the second idea' or 'apply it' using the conversation and the last user request. Carry over agreed details and exact lettering. Exclude rejected ideas and remove conversational filler. For an edit state only the requested changes and what to preserve. Return only the instruction, no commentary or labels."""

# Keep high-cost false starts out of common advice and prompt-writing requests.
# Everything else goes through Qwen with the actual branch history.
ACCEPT = re.compile(
    r"(?=[a-z])"
    r"(?:(?:ok(?:ay)?|yeah|yep|sure|yes|great|sounds good|please)[,!. ]*){0,3}"
    r"(?:do (?:it|that)|go (?:ahead|for it)|apply (?:it|that|those changes)|make it so|let's do it)?"
    r"(?:[,!. ]*please)?[.! ]*", re.I)
# Match a request to use a previous prompt separately from a request to
# write one. The same match binds the proposed wording and its references.
PROMPT_REF = r"(?:(?:this|that|the|your|my) )?(?:(?:last|previous|above|following|final) )?prompt(?: above)?"
USING_PROMPT = re.compile(rf"\b(?:from|using|based on|with) {PROMPT_REF}\b", re.I)
RENDER_LAST = re.compile(
    r"(?:(?:can|could|would) you )?(?:please )?"
    rf"(?:use {PROMPT_REF} to )?(?:(?:generate|draw|render|create|make)(?: me)?|show me)"
    r"(?: (?:it|this|that|that one|this one|the result|"
    r"(?:(?:a|an|the|this|that) )?(?:new )?(?:image|picture|photo|illustration)))?"
    rf"(?: (?:from|using|based on|with|for) (?:{PROMPT_REF}|this|that|it))?"
    r"(?: now)?(?:,? please)?[.!? ]*", re.I)
PROMPT_REQUEST = re.compile(
    r"\b(?:give|write|revise|rewrite|draft|shorten|suggest|improve|recommend|generate|create|make|show|provide|want|need|craft|summari[sz]e|turn|condense)"
    r"\b.{0,50}\bprompts?\b|\b(?:prompts? for|what (?:should|would) (?:i|you) (?:type|prompt|write))\b", re.I)
PROMPT_REWRITE = re.compile(r"\b(?:into|as) (?:[\w-]+ ){0,4}prompt\b", re.I)
VISUAL_REQUEST = re.compile(
    r"\b(?:rate|assess|evaluate|review|critique|inspect|describe|analy[sz]e|compare|look (?:again )?at)\b"
    r".{0,32}\b(?:photos?|pictures?|images?|shots?|versions?|renders?)\b", re.I)
EDIT_ADVICE = re.compile(
    r"\b(?:critique|improve|change|better|fix|feedback|suggest|recommend|missing|what do you think|how can we make)\b", re.I)
ADVICE = re.compile(
    r"\b(?:what (?:would|should|could) (?:i|you|we) (?:change|improve|do|add|remove|fix)|what do you think"
    r"|how (?:would|could|should|can|do) (?:i|you|we)|any (?:ideas|suggestions|recommendations)"
    r"|give me (?:\w+ ){0,3}ideas|brainstorm|critique|feedback on"
    r"|(?:don['’]t|do not) (?:actually )?(?:render|generate|edit|draw)|no images? yet)\b", re.I)
DIRECT_IMAGE = re.compile(
    r"^(?:please )?(?:(?:generate|draw|render|create|make|illustrate) (?:me )?(?:(?:an?|the|this|that|another|new) ){0,2}"
    r"(?:image|picture|photo|poster|illustration|portrait|scene|second one|first one|third one|#\d+)"
    r"|(?:an? )?(?:\w+ ){0,3}(?:photograph|photo|painting|portrait|illustration|watercolor|poster|drawing) of)\b", re.I)


def route(req, ask):
    """Honor explicit actions first. Ask for a combined action and reply type otherwise."""
    if req["mode"] != "auto":
        return req["mode"]
    message = req["message"].strip()
    has_image = bool(req["active"] or req["attachments"])
    if ADVICE.search(message) or VISUAL_REQUEST.search(message) or PROMPT_REWRITE.search(message):
        return "chat"
    if re.fullmatch(r"(?:great|thanks|thank you|nice|ok|okay|perfect|love it)[.! ]*", message, re.I):
        return "chat"
    if req.get("offer") in MODES[1:] and ACCEPT.fullmatch(message):
        return req["offer"]
    if req["previous"] and RENDER_LAST.fullmatch(message):
        if re.search(r"\bnew (?:image|picture|photo|illustration)\b", message, re.I):
            return "generate"
        return "edit" if req.get("offer") == "edit" and has_image else "generate"
    if (refs.idea_number(message, req["previous"]) and
            (req.get("offer_refs") or re.match(r"^(?:generate|render|draw|make)\s+", message, re.I))):
        return "generate"
    # In "generate an image using this prompt: …", the object of
    # "generate" is the image. The supplied prompt is input to that request.
    request = USING_PROMPT.split(message, maxsplit=1)[0]
    if PROMPT_REQUEST.search(request):
        return "chat"
    if has_image and not message.endswith("?") and re.fullmatch(
            r"(?:\s*(?:image|photo|picture)\s*#?\d+\s+(?:for|as)\s+(?:the\s+)?"
            r"(?:subject|character|person|style|background|location|scene|setting|canvas)[,.;\s]*){2,}", message, re.I):
        return "edit"
    if has_image and refs.PLACEMENT.search(message) and not re.search(
            r"\b(?:new|ideas?|advice|suggestions?|prompts?|list|story|explanation|writing|words|text)\b", message, re.I):
        return "edit"
    if DIRECT_IMAGE.search(request) and not re.search(r"\b(ideas?|advice|suggestions?|prompts?)\b", request, re.I):
        if not has_image and not req["previous"]:
            return "generate"
        if re.match(r"^(?:please )?(?:generate|draw|render|create|make|illustrate)\b", message, re.I):
            return "generate" if not has_image or re.search(r"\b(new|scratch|another|different)\b", message, re.I) else "edit"
    return classify(req, ask)


def classify(req, ask):
    """Read only the recent text, before loading any pixels."""
    has_image = bool(req["active"] or req["attachments"])
    data = {"previous": req["previous"][-8:], "has_image": has_image, "latest_user_message": req["message"]}
    q = json.dumps(data, ensure_ascii=False) + "\nResponse type (one digit):"
    intent = INTENTS.get(ask(ROUTE, q, limit=2))
    if intent == "edit" and not has_image:
        return "chat"
    if intent == "answer" and (not has_image or req["attachments"]):
        return "chat"
    return intent or ("inspect" if has_image else "chat")


def images_for(req, action):
    """Keep on-screen numbering stable. Retrieve original files on this branch only."""
    text = req["message"]
    base, uploads = req["active"], req["attachments"]
    prior = req["uploads"]
    discussed = req["discussed"][:6]
    old = re.search(r"\b(original|earlier|previous|first (?:photo|image|picture)|initial|uploaded|before|again|back|same (?:person|people|references?))\b", text, re.I)
    numbered = re.search(r"\b(?:image|reference|photo|picture)\s*#?\s*\d+\b", text, re.I)
    if req["pinned"]:
        names = [req["pinned"], *uploads]
    elif (action == "edit" and not uploads and len(req["timeline"]) > 1 and
          (refs.PLACEMENT.search(text) or re.search(r"\b(?:match|copy|borrow|transfer) (?:the )?(?:drawing )?style\b", text, re.I))):
        # For an unnamed transfer, match recent pictures by their content, in
        # conversation order, even when all of them were generated here.
        names = [name for name in req["timeline"] if name][-6:]
        if base and base not in names:
            names.insert(0, base)
    elif action == "generate":
        reuse = old or numbered or re.search(r"\b(this (?:image|photo|picture)|these|those|same|references?|from it|with (?:him|her|them))\b", text, re.I)
        accepting = req["offer"] == "generate" and (RENDER_LAST.fullmatch(text) or ACCEPT.fullmatch(text))
        if accepting and discussed and not uploads:
            return list(dict.fromkeys([base, *discussed]))
        names = ([base] if base and reuse else []) + uploads
        if reuse and not uploads:
            names.extend(prior[:6])
    else:
        names = ([base] if base else []) + uploads
        if not uploads:
            names.extend(discussed)
        if not uploads and (old or numbered or base in prior):
            names.extend(prior[:6])
        if old and len(req["versions"]) > 1:
            names.extend([req["versions"][-1], req["versions"][1]])
    unique = list(dict.fromkeys(names))
    if len(uploads) == 50 and len(unique) > 50:
        raise ValueError("The current image counts toward the 50-image limit. Remove one attachment.")
    return unique[:50]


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


def decoder(clip, seed):
    from comfy.text_encoders.token_stream import stream_generated_tokens

    def ask(system, message, *, history=(), images=(), limit=256, stream=None, on_tokens=None, labels=None):
        def turn(role, text):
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
        tokens = clip.tokenize(prompt + "<|im_start|>assistant\n", images=list(images), skip_template=True)
        last = 0

        def preview(ids):
            nonlocal last
            if on_tokens:
                on_tokens(ids)
            if stream and time.monotonic() - last >= 0.12:
                last = time.monotonic()
                stream(clip.decode(ids).rstrip("\ufffd").strip())

        with stream_generated_tokens(preview):
            ids = clip.generate(tokens, do_sample=bool(stream), temperature=0.65, top_k=20,
                                top_p=0.85, max_length=limit, seed=seed)
        return clip.decode(ids).strip()

    return ask


ORDER = """Assign the numbered photos to an image editing request. Respond with a comma-separated list of ONLY the image numbers used. The FIRST is the canvas (the destination scene to keep, where the edit happens). Then list each other required source once. Never include unrelated photos. If the scene is unclear reply 0.
"Put the woman from image 1 into the room in image 3. Draw it in the style of image 4." -> 3,1,4
"Use the colors of image 2 to restyle image 1." -> 1,2
"Remove a tree from image 3." -> 3
"Add the dog in image 4 to image 2." -> 2,4
"Take the subject in image 2 and put them into the setting from image 1." -> 1,2
"Image 1 for the subject, image 2 for style, image 3 for the background." -> 3,1,2"""
VISUAL = """Look at the numbered pictures to select ONLY the inputs needed for an image edit. Reply with just comma-separated image numbers. The FIRST number must be the destination scene, where the edit happens. Then give the other pictures to take content or style from, once each. A subject moved INTO another location is a donor, the destination scene is the canvas. Leave out unrelated pictures. If unclear return 0.
Example: Image 1 shows a bird, 2 shows a car, 3 shows a ship. 'Put the bird on the ship' -> 3,1"""
ROLES = """Extract the visual subjects to match to pictures in an image edit. List short concrete visual phrases, one per line, for these roles:
Scene = location to preserve, where the edit happens
Source = object or person to add from a different photo
Style = optional artwork to copy the style from
If a role isn't mentioned, skip that line. Use exact visual terms from the request."""
ALIGN = """Identify which numbered photo matches each given description. Reply ONLY with comma separated image numbers, one for each description, in order, including the scene first. Do not repeat numbers. If no match for a description, write 0 for that number."""


def indices(reply, size, *, partial=False):
    if not re.fullmatch(r"\d{1,2}(?:\s*,\s*\d{1,2})*", reply):
        return []
    result = [int(n) - 1 for n in reply.split(",")]
    if partial and result[0] >= 0:
        # A zero means that the second pass couldn't identify that donor.
        # A missing destination must still trigger clarification.
        result = [n for n in result if n >= 0]
    return result if all(0 <= n < size for n in result) and len(set(result)) == len(result) else []


def choose_canvas(ask, message, pictures):
    """Confirm the destination two ways before filtering visual distractors."""
    size = len(pictures)
    direct = indices(ask(VISUAL, message, images=pictures, limit=3 * size + 2), size)
    plan = ask(ROLES, message, limit=64)
    phrases = [line.strip() for line in plan.splitlines() if line.strip() and
               not re.search(r"not (?:specified|mentioned|applicable)|\bnone\b", line, re.I)]
    match = ask(ALIGN, "\n".join(phrases), images=pictures, limit=3 * size + 2)
    matched = indices(match, size, partial=True)
    if not direct or not matched or direct[0] != matched[0]:
        return None
    if len(phrases) == len(matched) and set(direct).issubset(matched):
        style = next((i for i, role in enumerate(phrases, 1) if re.match(r"style\b", role, re.I)), None)
        return matched, style
    if len(matched) == 1 and len(direct) == 2 and "," not in match:
        return matched, None
    return direct, None


def reorder(names, index, instruction):
    """Apply the same permutation to image numbers and files."""
    ordered = [names[index], *names[:index], *names[index + 1:]]
    return ordered, refs.renumber(instruction, range(1, len(names)+1),
                                   [ordered.index(name)+1 for name in names])


def chat_reply(req, ask, phase, stream, intent, bound, names):
    message = req["message"]
    # A new attachment or an explicitly named image always wins. Omitting
    # pixels for one reply never clears the branch's active image or uploads.
    explicit = bool(req["attachments"] or req["pinned"] or bound)
    # Advice and manual Chat are already locked to a text response. They
    # bypassed the classifier in route, so use it here only for formatting
    # and vision. A classifier result cannot turn a question into a render.
    if names and VISUAL_REQUEST.search(message):
        intent = "inspect"
    elif intent == "chat" and names and not explicit:
        intent = classify(req, ask)
        if intent in ("generate", "edit"):
            intent = "inspect"
    inspect = explicit or intent == "inspect"
    pictures = []
    if inspect and names:
        phase("references")
        pictures = read_images(req["directory"], names)
    single_prompt = PROMPT_REWRITE.search(message) or (
        (intent == "prompt" or PROMPT_REQUEST.search(message)) and
        not re.search(r"\b(?:ideas|options|prompts|suggestions)\b", message, re.I))
    system, question = CHAT, bound.text if bound else message
    if bound and single_prompt:
        system = REFERENCE_PROMPT
        question += '\nUse "image" followed by its number to refer to each picture. Start the prompt with an action verb such as Place.'
    else:
        guidance = GUIDANCE.get("prompt" if single_prompt else intent)
        if guidance:
            question += "\n\n" + guidance + " Respect any length, format or language the user requested."
    phase("reply")
    text = ask(system, question, history=req["previous"], images=pictures,
               labels=bound.labels if bound else None, limit=1024, stream=stream)
    if not text:
        raise ValueError("Qwen returned an empty reply.")
    result = {"action": "chat", "reply": text}
    # Carry the proposed edit's target through a text-only refinement, even
    # when the user discussed a specific older version rather than the latest.
    refining = not explicit and intent in ("recommend", "followup", "prompt")
    editing = refining and req["offer"] == "edit"
    if single_prompt:
        edit = editing or re.search(r"\b(?:edit|remove|replace|change|modify|fix)\b", message, re.I)
        result["offer"] = "edit" if names and edit else "generate"
    elif names and (intent == "recommend" or editing or (inspect and EDIT_ADVICE.search(message))):
        result["offer"] = "edit"
    if bound and (result.get("offer") or refs.IDEAS.search(text)):
        result["offer_refs"] = {"files": names, "labels": bound.labels}
    elif refining and req.get("offer_refs") and result.get("offer"):
        result["offer_refs"] = req["offer_refs"]
    return result


def respond(clip, req, phase, stream):
    ask = decoder(clip, req["seed"])
    phase("intent")
    message, previous = req["message"], req["previous"]
    choice = req.get("choices")
    picked = refs.choice_number(message, len(choice)) if choice else None
    if picked is not None and req["mode"] == "auto" and not req["attachments"]:
        if not 1 <= picked <= len(choice):
            return {"action": "chat", "choices": choice, "pending_instruction": req["pending_instruction"],
                    "reply": f"Please pick an image between 1 and {len(choice)}."}
        names, instruction = reorder(choice, picked-1, req["pending_instruction"])
        return {"action": "edit", "instruction": instruction, "images": names}
    intent = route(req, ask)
    action = intent if intent in ("generate", "edit") else "chat"
    accepting = req.get("offer") == action and (RENDER_LAST.fullmatch(message) or ACCEPT.fullmatch(message))
    try:
        bound = refs.bind(req, action)
    except refs.Unavailable as exc:
        return {"action": "chat", "reply": str(exc)}
    if accepting and not req["attachments"] and not req["pinned"] and req.get("offer_refs"):
        if not req["offer_refs"]["files"]:
            return {"action": "chat", "reply": "A reference for that proposal is missing. Please attach it again."}
        bound = refs.Selection(previous[-1][1], **req["offer_refs"])
    names = bound.files if bound else images_for(req, action)
    if action == "chat":
        return chat_reply(req, ask, phase, stream, intent, bound, names)
    if action == "edit" and not names:
        return {"action": "chat", "reply": "Which image should I edit? Attach a picture or open a previous image."}

    instruction = bound.compact() if bound else message
    if accepting and bound and action == "edit":
        instruction = "Apply these suggested visual changes. Preserve everything else.\n" + instruction
    if previous and not req["pinned"] and not bound:
        selection = None
        if action == "generate" and not names:
            number = refs.idea_number(message, previous)
            if number and req.get("offer_refs"):
                names = req["offer_refs"]["files"]
                if not names:
                    return {"action": "chat", "reply": "A reference for that idea is missing. Please attach it again."}
            if req.get("creative_freedom") == "low" or names:
                selection = creative_freedom.selected_idea(str(number) if number else message, previous)
                if selection and names:
                    selection = refs.Selection(selection, **req["offer_refs"]).compact()
        if accepting:
            # Keep the proposal verbatim. Rewriting a simple acceptance can
            # introduce details the user and assistant never discussed.
            instruction = previous[-1][1]
            if action == "edit":
                instruction = "Apply these suggested visual changes. Preserve everything else.\n" + instruction
        elif selection:
            instruction = selection
        elif (not req["attachments"] and action == "generate" or
              re.search(r"\b(that|them|both|idea|above|suggestions?|earlier|previous|second|third|same|those|do it|apply it|go ahead)\b|#\d", message, re.I)
              or ACCEPT.fullmatch(message)):
            phase("resolve")
            task = "Edit the current image" if action == "edit" else "Create a new image"
            instruction = ask(RESOLVE, task + ". User request: " + message, history=previous, limit=320)
            if not instruction:
                raise ValueError("Could not resolve the image request. Please describe it in more detail.")
    matched_style = None
    if len(names) > 1 and not req["pinned"] and (action == "edit" or accepting and bound):
        phase("references")
        # Put the destination first for both edits and accepted proposals.
        # A new composition can proceed without an identifiable canvas.
        order = None
        if bound and all(re.search(rf"\bimage {i}\b", instruction, re.I) for i in range(1, len(names)+1)):
            order = indices(ask(ORDER, instruction, limit=3 * len(names) + 2), len(names))
            if order:
                names, instruction = reorder(names, order[0], instruction)
        elif action == "edit":
            pictures = read_images(req["directory"], names)
            order, style = choose_canvas(ask, instruction, pictures) or (None, None)
            if order:
                if bound:
                    names, instruction = reorder(names, order[0], instruction)
                else:
                    names = [names[i] for i in order]
                    matched_style = style
        if not order and action == "edit":
            return {"action": "chat", "choices": names, "pending_instruction": instruction,
                    "reply": "Which image should I change? Pick a photo below or reply with its number. I’ll use the others as references."}
    result = {"action": action, "instruction": instruction, "images": names}
    if not req["pinned"]:
        style = refs.global_style(instruction, len(names), matched_style)
        if style:
            phase("resolve")
            caption = refs.art_caption(ask, instruction, style, read_images(req["directory"], names))
            if caption:
                result.update(style_reference=style, art_caption=caption)
    return result
