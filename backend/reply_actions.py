"""Decide which actions fit a completed reply. Only the app binds files and executes actions."""

import json

from library import PHOTO


CHECKS = {
    "edit": """Does the assistant reply recommend a specific visual change that can be applied to an existing image as ONE coherent edit? Reply with one digit only.
0 = No. Reject options that require a choice, unresolved alternatives, requests for clarification, vague ideas, descriptions, hypothetical examples, praise, negative advice, or recommendations to leave it alone.
1 = Yes. The assistant actually recommends a concrete change or a set of compatible changes. First-person suggestions, and edits with constraints to preserve something, count.
Decide from the assistant reply, not the user request. If unsure return 0.""",
    "prompt": """You are reviewing a proposed prompt for an image model. All referenced pictures are available. Does this text describe one specific image to create or one edit to perform? Instructions about placing subjects from numbered reference images count as finished prompts. Reply 1 if it gives one usable prompt. Reply 0 for an unanswered question, refusal, advice about prompting or multiple alternative prompts. Only output the digit.""",
    "keep": """Does the reply explain or summarize the same visual idea as the pending proposal? Output one digit only.
1 = Yes, the subject and change agree in meaning. Different phrasing and explanations of the effect are fine.
0 = No, the reply discusses a different subject or a different change, even if it sounds like an explanation. Also reject withdrawals, contradictions, alternatives, unrelated replies and uncertainty.""",
}


def candidate(intent, prior, has_image):
    """Limit the available action before asking whether the reply supports it."""
    if intent == "followup" and prior in ("edit", "generate"):
        return "keep"
    if intent == "prompt":
        return "prompt"
    if has_image and intent in ("inspect", "recommend", "critique", "followup"):
        return "edit"
    return None


def confirm(ask, check, message, reply, proposal=None):
    """One greedy token, no image input and no model-authored file IDs or commands."""
    if check == "keep":
        if not proposal:
            return False
        # Compare the two texts directly. A question like "Why?" by itself
        # says nothing about whether the answer still supports the same plan.
        data = f"Proposed image or change:\n{proposal}\n\nFollow-up reply:\n{reply}\n\nDecision:"
    else:
        # A prompt can refer to pictures the user didn't name again this turn.
        context = {"reply": reply} if check == "prompt" else {"user": message, "reply": reply}
        data = json.dumps(context, ensure_ascii=False)
    return ask(CHECKS[check], data, limit=1) == "1"


def suggestions(turn):
    """Expose the same button data for live turns and saved conversations."""
    choices = turn.get("choices")
    if choices:
        if not isinstance(choices, list) or not all(isinstance(n, str) and PHOTO.fullmatch(n) for n in choices):
            return []
        return [{"type": "select_image", "image_id": name[:-4]} for name in choices]
    kind = turn.get("offer")
    if kind not in ("edit", "generate"):
        return []
    meta = turn.get("meta") or {}
    instruction = meta.get("proposal") or turn.get("reply")
    if not isinstance(instruction, str) or not instruction.strip():
        return []
    return [{"type": kind, "instruction": instruction}]
