"""Branch-local memory and multimodal decisions for ChatDiffusion's chat composer."""

import json
import re
import time
from pathlib import Path

import creative_freedom
import image_references as refs
import reply_actions
from library import ID, PHOTO, load, uploads, visual_index


MODES = ("auto", "chat", "generate", "edit")
RECENT_TURNS = 12
STAGES = [{"id": "loading_model", "label": "Starting Qwen"},
          {"id": "load_encoder", "label": "Loading Qwen"},
          {"id": "intent", "label": "Reading conversation"},
          {"id": "references", "label": "Looking at images"},
          {"id": "resolve", "label": "Preparing prompt"},
          {"id": "thinking", "label": "Thinking locally"},
          {"id": "reply", "label": "Writing reply"},
          {"id": "actions", "label": "Checking suggested actions"}]


def stages(level):
    unused = "reply" if level == "thinking" else "thinking"
    return [stage for stage in STAGES if stage["id"] != unused]


def ancestors(directory, parent, *, image_lineage=False, text_limit=None):
    """Follow the conversation, or the actual inputs of a rendered version."""
    seen = set()
    while isinstance(parent, str) and ID.fullmatch(parent) and parent not in seen:
        seen.add(parent)
        item = load(directory, parent)
        if not item:
            break
        yield item
        if image_lineage:
            source = item.get("init_image")
            if item.get("edit_method") == "compose" or not isinstance(source, str) or not PHOTO.fullmatch(source):
                break
            parent = source[:-4]
        else:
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
    root = Path(directory)
    parent = job["meta"].get("parent")
    previous, versions, discussed = [], [], []
    memories = {}
    active = offer = choice = pending_instruction = focus = proposal = None
    legacy_offer = False
    batches = []
    uncached_text = []
    remaining = 14000

    def valid(name):
        return isinstance(name, str) and PHOTO.fullmatch(name) and (root / name).is_file()

    for item in ancestors(root, parent, text_limit=RECENT_TURNS):
        meta = item.get("meta") or {}
        # A branch is a link, never a chat turn. A revised first prompt
        # deliberately starts with an empty history.
        if item.get("action") == "branch":
            parent = meta.get("parent")
            continue
        i = len(batches)
        if i == 0:
            offer = item.get("offer")
            # Older entries only stored the button and the reply.
            if offer in ("edit", "generate"):
                legacy_offer = not meta.get("proposal")
                proposal = meta.get("proposal") or item.get("reply")
            # A discussion can have a subject before it has an actionable plan.
            focus = meta.get("focus_refs") or meta.get("offer_refs")
            candidates = item.get("choices")
            if isinstance(candidates, list) and candidates and all(valid(name) for name in candidates):
                choice = candidates
                pending_instruction = meta.get("pending_instruction") or meta.get("message")
        attached = uploads(item)
        if i >= RECENT_TURNS and not attached and not item.get("image"):
            uncached_text.append((item["id"], meta.get("parent")))
            continue
        # Preserve slots for missing files. Deleting image 2 must not turn 3 into 2.
        slots = [name if valid(name) else None for name in attached]
        image = item["id"] + ".png" if item.get("image") else None
        if image and not valid(image):
            image = None
        batches.append((slots, bool(item.get("image")), image))
        for name in slots:
            if name:
                memories[name] = None
        if image:
            versions.append(image)
        if not active:
            if versions:
                active = versions[0]
            elif attached:
                # Uploads numbered from 2 were shown alongside an existing
                # canvas. Keep the most recent such batch available for the
                # follow-up, and keep looking for image 1 on this branch.
                batch = [name for name in slots if name]
                if not discussed:
                    discussed = batch
                if meta.get("first_number", 1) == 1 and batch:
                    active = batch[0]
        if remaining > 0 and i < RECENT_TURNS:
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
    if uncached_text:
        visual_index(root).backfill(uncached_text)
    if parent and not previous:
        raise ValueError("The previous turn did not finish. Select a completed turn and try again.")
    timeline, upload_order, render_order = [], [], []
    for batch, rendered, image in reversed(batches):
        upload_order.extend(batch)
        timeline.extend(batch)
        if rendered:
            render_order.append(image)
            timeline.append(image)
    if legacy_offer and discussed and not focus:
        # Old replies only saved the offer. Reconstruct the batch shown with it.
        files = list(dict.fromkeys(([active] if active else []) + discussed))
        focus = proposal_sources(files, None)
    if focus and any(name not in timeline or not name for name in focus["files"]):
        focus = {"files": [], "labels": []}
    return {"operation": "talk", "directory": str(root), "previous": previous,
            "message": job["instruction"], "mode": job["mode"], "seed": job["seed"],
            "effort": job.get("effort", "auto"),
            "edit_size": job.get("edit_size"),
            "attachments": job["meta"]["attachments"], "pinned": job.get("pinned"),
            "active": active or next(iter(discussed), None), "discussed": discussed,
            "uploads": list(memories), "versions": versions,
            "timeline": timeline, "upload_order": upload_order, "render_order": render_order,
            "focus_refs": focus, "proposal": proposal,
            "accept_offer": job.get("accept_offer", False), "choice_id": job.get("choice_id"),
            "creative_freedom": job.get("requested_freedom", creative_freedom.DEFAULT),
            "offer": offer, "choices": choice, "pending_instruction": pending_instruction}


_ROUTE = """Choose exactly ONE digit for the latest user message. Use conversation history for context. Do not answer it.
0 = Answer in words without inspecting the picture, including unrelated questions, compliments, thanks, refusals and requests to wait.
1 = {new_image} Includes posters with quoted text and trying a selected concept in a style.
2 = EDIT the current image now with new instructions or changes to a proposal.{variant}
3 = Inspect images to answer a visual question, compare, describe or rate.
4 = {plan} "How would you do it?"
5 = Explain or summarize a previous answer in words. "Why would that work?"
6 = Write or revise a single image prompt, or change the wording as text.
7 = Brainstorm or list ideas as text.
8 = Accept a pending proposal EXACTLY, with no modifications. "Generate it", "Yes, do that", "Go ahead".
9 = Inspect the picture to suggest improvements or give a critique. "What would you improve?"
{review}Only explicit requests to create or change a picture now may return 1, 2 or 8. Never treat negations, hypothetical or tentative discussion ("what if...") or deferred requests ("don't generate it yet") as approval. A compliment like "I love this" is not a request. If unsure choose 0."""

def _route_prompt(*, new_image="Render a NEW image now from a description or chosen idea.", variant=""):
    return _ROUTE.format(new_image=new_image, variant=variant, review="",
                         plan="Give an actionable plan for improving an image, based on previous advice.")


ROUTE = _route_prompt()
PENDING_EDIT_ROUTE = _route_prompt(variant=" Applying the proposal as given is 8.")
IDEA_ROUTE = _route_prompt(
    new_image="Render a NEW image, including trying a chosen idea in a particular medium. "
              "A request to try a visual style on a concept is 1 unless the user asks for text.")
# A discussion has a canvas but no pending proposal. The requested output
# may still be a plan for review, even when it specifies exact changes.
DISCUSSION_ROUTE = _ROUTE.format(
    new_image="Start a completely new picture. Changing the appearance of a subject in the existing picture is 2.",
    plan="Propose, recommend or describe a specific edit in words for review, including a plan based on earlier ideas.",
    variant=" Includes requests to try or make a version based on a chosen idea.",
    review="When the requested output is an edit proposal or plan, choose 4 even if it specifies exact changes. ")

# The decision is made before loading any pixels. Only explicit
# rendering intents may leave chat. Unknown output falls back to normal chat.
INTENTS = {"0": "chat", "1": "generate", "2": "edit", "3": "inspect",
           "4": "recommend", "5": "followup", "6": "prompt", "7": "ideas",
           "8": "accept", "9": "critique"}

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
    "critique": "Inspect the picture. If changes would help, recommend specific visual improvements. "
                "If it already works, say so. Do not claim to have applied any changes.",
    "ideas": "Give distinct ideas that fit the request. Keep each idea concise.",
}

CHAT = """You are ChatDiffusion, a helpful local conversational assistant with vision. Answer the user's actual question naturally and concisely in their language. You can discuss any topic, write, brainstorm, and critique images. You have no web access. For creative ideas give a short numbered list of distinct, concrete options. For a request for a specific image prompt, return the finished prompt itself, ready to render. If asked to explain a prompt or a technique, just answer the question. Do not pretend to have generated an image in a text reply. The app can render or edit when asked."""

REFERENCE_PROMPT = """Write the requested image prompt. Describe one finished image in the user's language and follow the requested length. The user is directing a change. Give their instructions priority over the poses and backgrounds you see now. Keep the subject, destination and style assigned to the specified image numbers. Explicitly name each source by its supplied number. Describe the subject in the requested new location and omit its old surroundings. Return only the finished prompt."""

RESOLVE = """Write one self-contained visual instruction for an image model, in the user's language. Resolve references like 'that', 'the second idea' or 'apply it' using the conversation and the last user request. Carry over agreed details and exact lettering. Exclude rejected ideas and remove conversational filler. For an edit state only the requested changes and what to preserve. Return only the instruction, no commentary or labels."""


def route(req, ask):
    """One decision for free text. UI commands and explicit render modes are deterministic."""
    if req.get("accept_offer"):
        if not req.get("proposal") or req["mode"] != req["offer"] or req["attachments"] or req["pinned"]:
            raise ValueError("This proposal is no longer available. Reopen the original reply.")
        return "accept"
    if req["mode"] in ("generate", "edit"):
        return req["mode"]
    intent = classify(req, ask)
    if req["mode"] == "chat" and intent in ("generate", "edit", "accept"):
        return "inspect" if req["active"] or req["attachments"] else "chat"
    return intent


def classify(req, ask):
    """Score one digit with the resident encoder before loading pixels."""
    has_image = bool(req["active"] or req["attachments"])
    data = {"previous": req["previous"][-8:], "has_image": has_image}
    pending = req.get("offer") if not (req["attachments"] or req.get("pinned")) else None
    if pending:
        data["pending_proposal"] = pending
    data["latest_user_message"] = req["message"]
    q = json.dumps(data, ensure_ascii=False) + "\nResponse type (one digit):"
    policy = ROUTE
    if pending == "edit":
        policy = PENDING_EDIT_ROUTE
    elif not pending and not req["attachments"] and req["previous"]:
        policy = DISCUSSION_ROUTE if req["active"] else IDEA_ROUTE
    intent = INTENTS.get(ask(policy, q, limit=1))
    if intent == "accept" and not pending:
        return "chat"
    return intent or ("inspect" if has_image else "chat")


def images_for(req, action):
    """Keep on-screen numbering stable. Retrieve original files on this branch only."""
    text = refs.instructions(req["message"])
    base, uploads = req["active"], req["attachments"]
    prior = req["uploads"]
    discussed = req["discussed"]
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
    if len(unique) > 50:
        raise ValueError("The current image counts toward the 50-image limit. Remove one attachment.")
    return unique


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
    from comfy.text_encoders.token_stream import stream_generated_tokens
    from thinking import answer_ids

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
        prefix = "<|im_start|>assistant\n" + ("<think>\n" if deliberate else "")
        tokens = clip.tokenize(prompt + prefix, images=list(images), skip_template=True)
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
                stream(clip.decode(ids).rstrip("\ufffd").strip())

        with stream_generated_tokens(preview):
            ids = clip.generate(tokens, do_sample=bool(stream), temperature=0.65, top_k=20,
                                top_p=0.85, max_length=limit + (2048 if deliberate else 0), seed=seed)
        if deliberate:
            ids = answer_ids(ids)
            if not ids:
                raise ValueError("Thinking reached its limit before answering. Try a shorter request or use Auto.")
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
    # Ask the second question in the opposite presentation order. Always
    # compare file positions in the original order, never the model's labels.
    match = ask(ALIGN, "\n".join(phrases), images=pictures[::-1], limit=3 * size + 2)
    matched = [size - 1 - i for i in indices(match, size, partial=True)]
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


def proposal_sources(names, bound):
    return {"files": names, "labels": bound.labels if bound else list(range(1, len(names) + 1))}


def chat_reply(req, ask, phase, stream, intent, bound, names, writer=None):
    explicit = bool(req["attachments"] or bound)
    inspect = explicit or intent in ("inspect", "critique")
    pictures = []
    if inspect and names:
        phase("references")
        pictures = read_images(req["directory"], names)
    system, question = CHAT, bound.text if bound else req["message"]
    history = req["previous"]
    selected = creative_freedom.selected_idea(question, history) if not explicit and intent == "prompt" else None
    if selected:
        # The prompt writer sees the selected concept, without competing options.
        question += "\nBase the prompt on this selected concept. Keep its subject and setting.\n" + selected
        history = history[:-2]
    if bound and intent == "prompt":
        system = REFERENCE_PROMPT
        question += '\nUse "image" followed by its number to refer to each picture. Start the prompt with an action verb such as Place.'
    elif intent in GUIDANCE:
        question += "\n\n" + GUIDANCE[intent] + " Respect any length, format or language the user requested."
    phase("thinking" if writer else "reply")
    if req.get("effort") == "fast":
        system += " Be concise. Give the answer directly unless the user requests detail."
    write = writer or ask
    text = write(system, question, history=history, images=pictures,
               labels=bound.labels if bound else None, limit=1024, stream=stream)
    if not text:
        raise ValueError("Qwen returned an empty reply.")
    result = {"action": "chat", "reply": text}
    if writer:
        result["engine"] = "qwen3-vl-thinking"
    prior = req["offer"] if not explicit else None
    focus = None
    if inspect and names:
        focus = proposal_sources(names, bound)
    elif intent in ("recommend", "followup", "prompt"):
        focus = req["focus_refs"]
        if focus and not focus["files"]:
            # Keep the missing target through discussion. Never substitute the canvas.
            return dict(result, focus_refs=focus)
    candidate = reply_actions.candidate(intent, prior, bool(names))
    if candidate:
        # Publish the complete reply before the optional text-only action check.
        if stream:
            stream(text)
        phase("actions")
        if reply_actions.confirm(ask, candidate, req["message"], text, req["proposal"]):
            if candidate == "keep":
                result.update(offer=prior, proposal=req["proposal"])
            elif candidate == "prompt":
                result.update(offer="edit" if prior == "edit" else "generate", proposal=text)
            else:
                result.update(offer="edit", proposal=text)

    if not focus and names and (result.get("offer") == "edit" or (intent == "prompt" and req["discussed"])):
        focus = proposal_sources(names, bound)
    if focus:
        result["offer_refs" if result.get("offer") else "focus_refs"] = focus
    return result


def respond(clip, req, phase, stream, *, writer=None):
    ask = decoder(clip, req["seed"])
    phase("intent")
    choice = req.get("choices")
    choice_id = req.get("choice_id")
    if choice_id is not None:
        # A thumbnail refers to an exact file on the parent turn. Never fall
        # back to interpreting its display text if a source has disappeared.
        if (not choice or choice_id + ".png" not in choice or not req["pending_instruction"]
                or req["mode"] != "auto" or req["attachments"] or req["pinned"]):
            raise ValueError("That image choice is no longer available. Reopen the original turn.")
    if choice and req["mode"] == "auto" and not req["attachments"]:
        picked = (choice.index(choice_id + ".png") + 1 if choice_id is not None
                  else refs.choice_number(req["message"], len(choice)))
        if picked is not None:
            if not 1 <= picked <= len(choice):
                return {"action": "chat", "choices": choice, "pending_instruction": req["pending_instruction"],
                        "reply": f"Please pick an image between 1 and {len(choice)}.", "decision": "picker"}
            names, instruction = reorder(choice, picked-1, req["pending_instruction"])
            return {"action": "edit", "instruction": instruction, "images": names, "decision": "picker"}
    intent = route(req, ask)
    try:
        result = plan(req, ask, phase, stream, intent, writer=writer)
    except refs.Unavailable as exc:
        result = {"action": "chat", "reply": str(exc)}
    return dict(result, decision=intent)


def render_inputs(req, action, accepting, ask, phase):
    """Bind a proposal, idea, or new instruction to its own set of source images."""
    message, previous = req["message"], req["previous"]
    explicit = req["pinned"] or req["attachments"]
    selected = None
    if action == "generate" and not accepting and not explicit:
        selected = creative_freedom.selected_idea(message, previous)

    # Explicit references and pinned canvases override an earlier discussion.
    if not accepting and not selected:
        bound = refs.bind(req, action)
        if bound:
            return bound.compact(), bound.files, True
        if explicit:
            return message, images_for(req, action), False

    revising = action == "edit" and req["offer"] == "edit" and req["mode"] == "auto"
    use_focus = accepting or selected or (action == "edit" and req["mode"] == "auto")
    saved = req["focus_refs"] if use_focus else None
    if saved and not saved["files"]:
        raise refs.Unavailable("A reference for that proposal is missing. Please attach it again.")

    if accepting:
        instruction = req["proposal"]
        if not instruction:
            raise refs.Unavailable("Which proposal should I use? Please describe it again.")
        if action == "edit":
            instruction = "Apply these suggested visual changes. Preserve everything else.\n" + instruction
    elif selected:
        instruction = selected + "\nUser direction for this scene: " + message
    elif previous and (action == "generate" or revising or refs.idea_number(message, previous)):
        phase("resolve")
        task = "Edit the current image." if action == "edit" else "Create a new image."
        if revising:
            task = "Revise this proposed edit:\n" + req["proposal"]
        instruction = ask(RESOLVE, task + "\nUser request: " + message, history=previous, limit=320)
        if not instruction:
            raise ValueError("Could not resolve the image request. Please describe it in more detail.")
    else:
        instruction = message

    if saved:
        bound = refs.Selection(instruction, **saved)
        return bound.compact(), bound.files, True
    if accepting or selected:
        return instruction, [req["active"]] if action == "edit" and req["active"] else [], False
    return instruction, images_for(req, action), False


def plan(req, ask, phase, stream, intent, *, writer=None):
    accepting = intent == "accept"
    action = req["offer"] if accepting else intent
    if action not in ("generate", "edit"):
        bound = refs.bind(req, "chat")
        names = bound.files if bound else images_for(req, "chat")
        return chat_reply(req, ask, phase, stream, intent, bound, names, writer)

    instruction, names, bound = render_inputs(req, action, accepting, ask, phase)
    if action == "edit" and not names:
        raise refs.Unavailable("Which image should I edit? Attach a picture or open a previous image.")
    matched_style = None
    if len(names) > 1 and not req["pinned"] and (action == "edit" or accepting and bound):
        phase("references")
        # Put the destination first for both edits and accepted proposals.
        # A new composition can proceed without an identifiable canvas.
        order = None
        direction = refs.instructions(instruction)
        if bound and all(re.search(rf"\bimage {i}\b", direction, re.I) for i in range(1, len(names)+1)):
            order = indices(ask(ORDER, direction, limit=3 * len(names) + 2), len(names))
            if order:
                names, instruction = reorder(names, order[0], instruction)
        elif action == "edit":
            pictures = read_images(req["directory"], names)
            order, style = choose_canvas(ask, direction, pictures) or (None, None)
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
