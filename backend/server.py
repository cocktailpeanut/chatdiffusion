"""Local HTTP service for Ideogram 4.6 generation, editing and image history."""

import argparse
import json
import os
import queue
import re
import shutil
import sys
import threading
import time
import uuid
from io import BytesIO
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit
import conversation
import creative_freedom
import engine46
import effort
import optional_models
import image_actions
import library
from job_errors import InferenceError, describe_failure
from render_process import InferenceSession

OUTPUT_DIR = os.environ.get("IDEOGRAM_OUTPUT_DIR") or os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "outputs")

jobs = {}
jobs_lock = threading.Lock()
job_queue = queue.Queue()
job_revision = 0
retired_revision = 0
RECENT_FINISHED = 128
queue_instance = uuid.uuid4().hex
thumbnail_slots = threading.BoundedSemaphore(2)


def thumbnail(path):
    """Bound concurrent full PNG decodes when the gallery first opens."""
    from PIL import Image

    with thumbnail_slots, Image.open(path) as image:
        image.thumbnail((560, 560), Image.Resampling.LANCZOS)
        buffer = BytesIO()
        image.convert("RGB").save(buffer, format="JPEG", quality=86)
        return buffer.getvalue()


def _publish_locked(job):
    """Under jobs_lock, publish a revision and bound the recent completion log."""
    global job_revision, retired_revision
    job_revision += 1
    job["revision"] = job_revision
    jobs[job["id"]] = job
    if job["status"] in ("done", "error") and len(jobs) > RECENT_FINISHED:
        finished = sorted((j["revision"], key) for key, j in jobs.items()
                          if j["status"] in ("done", "error"))
        for revision, key in finished[:-RECENT_FINISHED]:
            del jobs[key]
            retired_revision = revision


def update_job(job, **changes):
    with jobs_lock:
        job.update(changes)
        _publish_locked(job)


def public_job(job):
    fields = ("id", "created", "started_at", "stages", "status", "phase", "progress", "meta", "seed", "width", "height",
              "image", "init_image", "reference_images", "lora", "edit_size", "edit_method", "duration_ms", "error",
              "effort", "steps", "renderer", "upscale_mode", "model", "unchanged",
              "error_code", "retry", "canvas", "decision", "action", "reply", "creative_freedom", "factor", "expansion", "selection_bounds", "engine")
    item = {key: job[key] for key in fields if key in job}
    item.update(can_vary=image_actions.can_vary(job), canvas_pending=job["status"] in ("queued", "running"))
    if job.get("resolved") and job["status"] == "error":
        item["retry_of"] = job["id"]
    return item


def validate_parent(parent):
    """Accept a saved turn or one ahead of us in the same worker queue."""
    if parent is None:
        return
    if not isinstance(parent, str) or not conversation.ID.fullmatch(parent):
        raise ValueError("Invalid parent turn.")
    with jobs_lock:
        known = parent in jobs and jobs[parent]["status"] != "error"
    if not known and not os.path.isfile(os.path.join(OUTPUT_DIR, parent + ".json")):
        raise ValueError("Previous turn not found.")


def enqueue(batch, *, branch_origin=None):
    # Create the history link only after the action (including any mask or
    # margins) has passed validation. The selected image is the cutoff point.
    branch = None
    if branch_origin is not None:
        settings, = batch
        branch = branch_entry(settings["init_image"][:-4], origin=branch_origin)
        settings["meta"].update(parent=branch["id"], first_number=2)
    for settings in batch:
        library.keep_uploads(OUTPUT_DIR, [settings.get("init_image"), *settings.get("reference_images", [])])
    if branch:
        library.save(OUTPUT_DIR, branch)
    accepted = []
    with jobs_lock:
        if branch:
            _publish_locked(dict(branch))
        for settings in batch:
            job_id = uuid.uuid4().hex[:12]
            job = {
                "id": job_id, "created": time.time(),
                "status": "queued", "progress": {"value": 0, "max": 0},
                "requested_freedom": creative_freedom.DEFAULT, "selection": None, **settings,
            }
            if "mode" not in job:
                # A validated image command already specifies its action and inputs.
                job["meta"] = dict(job["meta"], permission="authorized")
            _publish_locked(job)
            accepted.append(public_job(job))
            job_queue.put(job_id)
    response = {"job_id": accepted[0]["id"], "item": accepted[0]}
    if branch:
        response["items"] = [branch, *accepted]
    elif len(accepted) > 1:
        response["items"] = accepted
    return response


def text_source(entry):
    """Only ordinary Ideogram text renders can be replayed with another prompt writer."""
    meta = entry.get("meta") or {}
    if (entry.get("engine") != "ideogram4.6" or not entry.get("image")
            or entry.get("action", "generate") != "generate" or entry.get("edit_method")
            or entry.get("init_image") or entry.get("reference_images") or entry.get("reference_image")
            or meta.get("layout") or meta.get("edit")):
        return None
    prompt = meta.get("render_prompt") or meta.get("message")
    if isinstance(prompt, str) and prompt.strip() and not engine46.has_caption(prompt, False):
        return prompt
    return None


def regeneration_request(image_id, freedom, parent=None):
    """Read trusted saved settings. Never turn a variation into an edit or replay later turns."""
    if not isinstance(image_id, str) or not conversation.ID.fullmatch(image_id):
        raise ValueError("Select a generated image to regenerate.")
    source = next(conversation.ancestors(OUTPUT_DIR, image_id), None)
    if not source or not (Path(OUTPUT_DIR) / (image_id + ".png")).is_file():
        raise ValueError("The original image is unavailable.")
    prompt = text_source(source)
    if not prompt or any(type(source.get(k)) is not int for k in ("seed", "width", "height")):
        raise ValueError("Regeneration needs a text-to-image result with a saved prompt and seed.")
    old = source["meta"]
    meta = {"message": old.get("message") or prompt,
            "parent": conversation.branch_parent(OUTPUT_DIR, parent) or old.get("parent"),
            "attachments": [], "render_prompt": prompt, "edit": False, "regenerated_from": image_id}
    # Root alternatives share one library card, without adding each other to the model context.
    if not meta["parent"]:
        meta["variant_root"] = old.get("variant_root") or image_id
    return dict(instruction=prompt, meta=meta, creative_freedom=freedom, seed=source["seed"],
                width=source["width"], height=source["height"], lora=source.get("lora"))


def branch_entry(source, side="assistant", origin=None):
    meta = conversation.branch_meta(OUTPUT_DIR, source, side, origin)
    entry = dict(id=uuid.uuid4().hex[:12], created=time.time(), action="branch", status="done", meta=meta)
    entry["canvas"] = library.canvas(entry, lambda key: library.load(OUTPUT_DIR, key),
                                     lambda key: (Path(OUTPUT_DIR) / (key + ".png")).is_file())
    return entry


def create_branch(body):
    """Publish a history link to all tabs without starting an inference job."""
    entry = branch_entry(body.get("source"), body.get("side", "assistant"), body.get("origin"))
    library.save(OUTPUT_DIR, entry)
    with jobs_lock:
        _publish_locked(dict(entry))
    return {"item": entry}


def identical_edit(source, output):
    """Compare the saved RGB pixels, independent of PNG encoding or metadata."""
    from PIL import Image, ImageChops

    with Image.open(source) as before, Image.open(output) as after:
        return before.size == after.size and ImageChops.difference(before, after).getbbox() is None


def finish(job, started, **result):
    if result.get("image"):
        from PIL import Image
        # Verify the PNG before publishing the result or comparing edited pixels.
        path = Path(OUTPUT_DIR) / (job["id"] + ".png")
        try:
            with Image.open(path, formats=["PNG"]) as output:
                if output.size != (result["width"], result["height"]):
                    raise ValueError("The saved image has unexpected dimensions. Please retry.")
                output.verify()
            if result["action"] == "edit" and result.get("init_image"):
                source = Path(OUTPUT_DIR) / result["init_image"]
                if source.is_file() and identical_edit(source, path):
                    result["unchanged"] = True
        except (OSError, SyntaxError) as exc:
            raise InferenceError("invalid_output", "The renderer did not save a complete PNG. Please retry.") from exc
    duration = round((time.monotonic() - started) * 1000)
    engine = result.pop("engine", None) or job.get("engine") or ("qwen3-vl" if result.get("action") == "chat" else "ideogram4.6")
    result["effort"] = job.get("effort", effort.DEFAULT)
    entry = dict(id=job["id"], created=job["created"], duration_ms=duration, meta=job["meta"],
                 engine=engine, **result)
    entry["canvas"] = entry["id"] if entry.get("image") else job.get("canvas")
    if job.get("decision"):
        entry["decision"] = job["decision"]
    library.save(OUTPUT_DIR, entry)
    update_job(job, status="done", **entry)


session = InferenceSession()


def stop_job(job_id):
    """The user stopped this message. A waiting job is dropped. A running one loses its inference
    process, which is the only way to interrupt the model, and the next job starts a new one."""
    with jobs_lock:
        job = jobs.get(job_id)
        if not job or job["status"] not in ("queued", "running"):
            return False
        running = job["status"] == "running"
        job["stopped"] = True
        if not running:
            job.update(status="error", error="Stopped.", error_code="stopped")
            _publish_locked(job)
        proc = session.proc if running else None
    if proc:
        proc.kill()
    return True


def worker():
    idle_seconds = 300
    while True:
        try:
            job_id = job_queue.get(timeout=idle_seconds)
        except queue.Empty:
            session.close()
            continue
        try:
            job = jobs[job_id]
            process_job(job, session)
            idle_seconds = 300 if job.get("action") == "chat" else 90
        finally:
            job_queue.task_done()


def process_job(job, session):
    started = phase_start = time.monotonic()
    phase_ms = {}

    def record_phase():
        nonlocal phase_start
        now = time.monotonic()
        phase = job["phase"]
        phase_ms[phase] = phase_ms.get(phase, 0) + round((now - phase_start) * 1000)
        phase_start = now

    with jobs_lock:
        if job["status"] != "queued":
            return
        job.update(status="running", phase="loading_model", started_at=time.time())
        _publish_locked(job)

    try:

        def on_progress(step, total):
            progress = {"value": step, "max": total}
            if total == 0:
                progress["unit"] = "tokens"
            update_job(job, progress=progress)

        def on_phase(phase):
            record_phase()
            update_job(job, phase=phase, progress={"value": 0, "max": 0})

        reply = prepare_turn(job, session, on_phase) if "mode" in job and not job.get("resolved") else None
        if reply is None:
            # One permission check for conversation turns, explicit commands and retries.
            action = job["action"]
            if (action not in ("generate", "edit", "upscale") or job.get("mode", action) not in ("auto", action)
                    or job["meta"].get("permission") != "authorized"):
                raise ValueError("The image request is incomplete or has not been approved.")
            reply = render_job(job, session, on_progress, on_phase)
        finish(job, started, **reply)
    except Exception as err:
        failure = describe_failure(job, err, OUTPUT_DIR)
        if job.get("stopped"):
            failure = dict(error="Stopped.", error_code="stopped")
        if job.get("resolved") and "retry" in failure:
            failure["retry"]["changes"]["retry_of"] = job["id"]
        update_job(job, status="error", **failure)
    finally:
        record_phase()
        print(json.dumps({
            "job": job["id"], "status": job["status"], "mode": job.get("mode"),
            "decision": job.get("decision"), "action": job.get("action"),
            "engine": job.get("engine"), "upscale_mode": job.get("upscale_mode"), "factor": job.get("factor"),
            "permission": job["meta"].get("permission"), "dispatch": job.get("dispatch"),
            "images": int(bool(job.get("init_image"))) + len(job.get("reference_images") or []),
            "elapsed_ms": round((time.monotonic() - started) * 1000),
            "last_phase": job["phase"], "phase_ms": phase_ms, "error_code": job.get("error_code"),
        }), file=sys.stderr, flush=True)
        if job["status"] != "error" or not job.get("resolved"):
            job.pop("selection", None)
        if job.pop("thinking_reserved", False):
            optional_models.thinking.release()


RENDER_SETTINGS = ("seed", "edit_size", "effort", "renderer", "lora", "requested_freedom",
                   "width", "height", "selection", "selection_bounds", "edit_method", "composition")


def retry_render(body, *, editing=False):
    """Requeue the authorized request. Only an offered size change can override it."""
    key = body["retry_of"]
    with jobs_lock:
        failed = jobs.get(key) if isinstance(key, str) else None
    mode = "edit" if editing else body.get("mode", "auto")
    parent = (body.get("meta") or {}).get("parent")
    if (not failed or failed["status"] != "error" or not failed.get("resolved")
            or failed["meta"].get("permission") != "authorized"
            or mode != failed["mode"] or (editing and body.get("init_image") != failed["init_image"])
            or (not editing or parent is not None) and parent != failed["meta"].get("parent")):
        raise ValueError("This failed render is no longer available. Please reopen the conversation.")
    fields = (*RENDER_SETTINGS, "mode", "decision", "resolved", "meta", "action", "instruction",
              "init_image", "reference_images", "stages")
    settings = {key: failed[key] for key in fields if key in failed}
    changes = (failed.get("retry") or {}).get("changes", {})
    if changes and all(body.get(key) == value for key, value in changes.items()):
        settings.update({key: changes[key] for key in ("edit_size", "width", "height") if key in changes})
    return settings


def prepare_turn(job, session, on_phase):
    """Complete a text reply or bind the render settings to this same job."""
    request = conversation.context(OUTPUT_DIR, job)
    # The same runtime answers the turn and renders it.
    request["backend"] = engine46.runtime()
    # The history records only new uploads. A direct edit can also reference existing results.
    if job.get("reference_images"):
        request["attachments"] = job["reference_images"]
    if request["pinned"] or request["attachments"]:
        # Keep explicit references in this request, but do not introduce
        # a second history slot for a picture already on this branch.
        known = set(request["timeline"])
        base = request["pinned"] or request["active"]
        fresh = [name for name in request["attachments"] if name not in known and name != base]
        if request["pinned"] and base not in known:
            fresh.insert(0, base)
        # The opened picture is kept apart from what the user attached, so a correction can send the attachments again.
        update_job(job, meta=dict(job["meta"], attachments=fresh, first_number=2 if base and base in known else 1,
                                  opened=request["pinned"]))
    result = dict(session.request(request, on_phase=on_phase,
                                  on_text=lambda text: update_job(job, action="chat", reply=text)))
    update_job(job, decision=result.pop("decision"))
    saved = {key: job.get(key) for key in RENDER_SETTINGS}
    if saved["selection"] is not None:
        saved["region_target"] = job["pinned"]
    if job["meta"].get("layout"):
        saved["layout"] = job["meta"]["layout"]
    if result["action"] == "chat":
        canvas = request["active"] or request["pinned"] or next(iter(request["attachments"]), None)
        update_job(job, canvas=canvas[:-4] if canvas else None, dispatch="text")
        return result
    files = result["images"]
    action = result["action"]
    allowed = set(request["timeline"] + request["attachments"] + [request["pinned"]]) - {None}
    if (action not in ("edit", "generate") or not allowed.issuperset(files) or (action == "edit" and not files)
            or not result["instruction"].strip() or len(set(files)) != len(files)):
        raise ValueError("The image request is incomplete.")
    if len(files) > engine46.MAX_REFERENCES:
        raise ValueError(f"That request uses {len(files)} pictures. The image model takes up to {engine46.MAX_REFERENCES}.")
    if saved.get("selection") is not None and (action != "edit" or files[0] != saved["region_target"]):
        raise ValueError("The selected area belongs to a different image. Select the area on the edit target.")
    if saved.get("composition") and (files or action != "generate"):
        raise ValueError("Layouts apply to a new image without references.")
    if action == "edit" and saved.get("selection") is None:
        # The size chosen for a new picture does not apply to an edit. render_job measures the source.
        saved = dict(saved, width=None, height=None)
    update_job(job, **{key: saved[key] for key in RENDER_SETTINGS if key in saved})
    instruction = result["instruction"]
    # This is the only place a conversation turn is allowed to render.
    meta = dict(job["meta"], permission="authorized", edit=action == "edit", render_prompt=instruction)
    if saved.get("composition"):
        meta["layout"] = saved["layout"]
        instruction = json.dumps(dict(high_level_description=instruction,
                                      compositional_deconstruction=saved["composition"]), ensure_ascii=False)
    on_phase("loading_model")
    update_job(job, action=action, instruction=instruction, meta=meta, resolved=True,
               init_image=files[0] if files else None, reference_images=files[1:],
               stages=engine46.render_stages(instruction, bool(files)))
    return None


def render_job(job, session, on_progress, on_phase):
    job_id = job["id"]
    base = job["init_image"]
    extras = job["reference_images"]
    if job.get("resolved"):
        if job["lora"] and job["lora"] not in engine46.available_loras():
            raise ValueError("The saved LoRA is unavailable. Restore it or start a new edit.")
        if job.get("renderer") == "mlx" and engine46.runtime() != "mlx":
            raise ValueError("The saved MLX renderer is unavailable. Restore it or start a new edit.")
        if job.get("effort") == "thinking" and not job.get("thinking_reserved"):
            optional_models.thinking.acquire()
            job["thinking_reserved"] = True
        if any(not (Path(OUTPUT_DIR) / name).is_file() for name in extras):
            raise ValueError("A saved reference is missing. Please attach it again.")
    compose = bool(base and job["action"] == "generate")
    if base:
        with jobs_lock:
            parent_job = jobs.get(base[:-4])
            failed = parent_job and parent_job["status"] == "error"
        base_path = os.path.join(OUTPUT_DIR, base)
        if failed or not os.path.isfile(base_path):
            raise ValueError("The source image did not finish. Select an earlier image or start a new creation.")
        if job["action"] == "upscale":
            # An earlier queued message may have failed. The selected pixels
            # are independent, so keep the result on the last durable turn.
            parent = job["meta"].get("parent")
            seen = set()
            with jobs_lock:
                while isinstance(parent, str) and parent in jobs and jobs[parent]["status"] == "error":
                    if parent in seen:
                        parent = base[:-4]
                        break
                    seen.add(parent)
                    parent = jobs[parent]["meta"].get("parent")
            if parent != job["meta"].get("parent"):
                update_job(job, meta=dict(job["meta"], parent=parent))
        if job.get("upscale_mode") == "natural":
            update_job(job, dispatch="render")
            session.close()
            result = session.request(dict(operation="upscale", reference=base_path, factor=job["factor"],
                                          output=os.path.join(OUTPUT_DIR, job_id + ".png")),
                                     on_progress=on_progress, on_phase=on_phase)
            return dict(action="upscale", edit_method="upscale", init_image=base, upscale_mode="natural",
                        factor=job["factor"], width=job["width"], height=job["height"],
                        image=f"/image/{job_id}.png", **result)
        if compose:
            update_job(job, edit_method="compose")
        elif job["action"] == "edit" and job["selection"] is None and not job.get("expansion") and not job.get("variation"):
            width, height = engine46.canvas(base_path, job["edit_size"])
            update_job(job, width=width, height=height, edit_method="edit")
    elif not engine46.has_caption(job["instruction"], False):
        update_job(job, creative_freedom=job["requested_freedom"])
    level = job.get("effort", effort.DEFAULT)
    steps = effort.steps(level, lora=job["lora"], selection=job["selection"],
                         expansion=job.get("expansion"))
    # A saved job renders on this installation's runtime.
    renderer = engine46.runtime()
    update_job(job, steps=steps, renderer=renderer, dispatch="render")
    effective = engine46.generate(
        steps=steps, effort=level, backend=renderer,
        prompt=job["instruction"], width=job["width"], height=job["height"], seed=job["seed"],
        output_path=os.path.join(OUTPUT_DIR, job_id + ".png"),
        init_image=os.path.join(OUTPUT_DIR, base) if base else None,
        reference_images=[os.path.join(OUTPUT_DIR, name) for name in extras], lora=job["lora"],
        selection=job["selection"], compose=compose, session=session, freedom=job["requested_freedom"],
        expansion=job.get("expansion"), upscale_factor=job.get("factor"),
        on_progress=on_progress, on_phase=on_phase,
    )
    image = f"/image/{job_id}.png"
    sidecar = {
        "image": image, "action": job["action"],
        "width": job["width"], "height": job["height"], "seed": job["seed"],
        "steps": steps, "renderer": renderer,
        "preset": engine46.PRESET if steps == 12 else "euler_6",
        "caption": None if "instruction_caption" in effective else effective,
    }
    if job["action"] == "upscale":
        sidecar.update(upscale_mode=job["upscale_mode"], factor=job["factor"])
    if "creative_freedom" in job:
        sidecar["creative_freedom"] = job["creative_freedom"]
    if base:
        sidecar.update(init_image=base, edit_method=job["edit_method"], edit_size=job["edit_size"])
        if job.get("expansion"):
            sidecar["expansion"] = job["expansion"]
        if job["selection"] is not None:
            sidecar["selection_bounds"] = job["selection_bounds"]
        if "instruction_caption" in effective:
            sidecar["instruction_caption"] = effective["instruction_caption"]
    if extras:
        sidecar.update(reference_images=extras)
    if job["lora"]:
        sidecar["lora"] = job["lora"]
    return sidecar


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):  # quiet; Pinokio captures stdout
        pass

    def send_json(self, status, value):
        body = json.dumps(value).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        url = urlsplit(self.path)
        if url.path == "/jobs":
            try:
                after = int(parse_qs(url.query).get("after", ["0"])[0])
            except ValueError:
                self.send_json(400, {"error": "Invalid queue cursor."})
                return
            with jobs_lock:
                # A sleeping tab can miss completions. Return all live jobs
                # alongside a request to merge saved history before advancing.
                expired = after < retired_revision
                snapshot = {"instance": queue_instance, "cursor": job_revision,
                            "history_required": expired,
                            "items": [public_job(job) for job in jobs.values() if expired or job["revision"] > after]}
            self.send_json(200, snapshot)
            return
        if self.path == "/models/thinking":
            self.send_json(200, optional_models.thinking.status())
            return
        if self.path == "/health":
            ready = engine46.available()
            self.send_json(200, {"status": "ok" if ready else "missing_weights", "engine": "ideogram4.6",
                                 "features": {"chat": ready, "branch": True, "branch_image": True, "text_to_image": ready, "native_edit": ready, "selection_edit": ready,
                                              "creative_freedom": creative_freedom.LEVELS, "efforts": effort.LEVELS,
                                              "mlx": engine46.mlx_available(),
                                              "upscale": [f for f in image_actions.NATURAL_MODELS if image_actions.upscale_ready(f)],
                                              "creative_upscale": [2, 4] if ready else [],
                                              "expand": ready, "variations": [2, 4] if ready else [], "seeded_variation": ready,
                                              "max_references": engine46.MAX_REFERENCES, "loras": sorted(engine46.available_loras())}})
            return

        if self.path.startswith("/job/"):
            job_id = self.path[len("/job/"):]
            with jobs_lock:
                job = jobs.get(job_id)
                if job:
                    job = public_job(job)
            if job is None:
                saved = library.load(OUTPUT_DIR, job_id)
                if saved and (saved.get("image") or saved.get("action") == "chat"):
                    job = public_job(dict(saved, status="done"))
            if job is None or job.get("action") == "branch":
                self.send_json(404, {"error": "unknown job"})
                return
            self.send_json(200, {
                "action": job.get("action"), "reply": job.get("reply"), "stages": job.get("stages", []),
                "status": job["status"],
                "phase": job.get("phase"),
                "progress": job.get("progress"),
                "image_url": job.get("image"),
                "seed": job.get("seed"),
                "width": job.get("width"),
                "height": job.get("height"),
                "edit_method": job.get("edit_method"),
                "unchanged": job.get("unchanged", False),
                "creative_freedom": job.get("creative_freedom"),
                "effort": job.get("effort"), "steps": job.get("steps"), "renderer": job.get("renderer"),
                "engine": job.get("engine"), "model": job.get("model"),
                "upscale_mode": job.get("upscale_mode"), "factor": job.get("factor"),
                "error": job.get("error"), "error_code": job.get("error_code"), "retry": job.get("retry"),
                "canvas": job.get("canvas"), "canvas_pending": job["canvas_pending"], "decision": job.get("decision"),
            })
            return

        if self.path == "/history":
            items = list(library.history(OUTPUT_DIR))
            for entry in items:
                if "creative_freedom" not in entry and text_source(entry):
                    # Pre-selector text renders used both Magic Prompt passes.
                    entry["creative_freedom"] = "high"
                entry["can_vary"] = image_actions.can_vary(entry)
            self.send_json(200, {"items": items})
            return

        if url.path.startswith("/image/"):
            name = os.path.basename(url.path[len("/image/"):])
            path = os.path.join(OUTPUT_DIR, name)
            if not (name.endswith(".png") and os.path.isfile(path)):
                self.send_json(404, {"error": "not found"})
                return
            preview = parse_qs(url.query).get("thumbnail") == ["1"]
            try:
                if preview:
                    data = thumbnail(path)
                    source, size = BytesIO(data), len(data)
                else:
                    size = os.path.getsize(path)
                    source = open(path, "rb")
            except (OSError, ValueError):
                self.send_json(404, {"error": "image unavailable"})
                return
            with source:
                try:
                    self.send_response(200)
                    self.send_header("Content-Type", "image/jpeg" if preview else "image/png")
                    self.send_header("Content-Length", str(size))
                    self.send_header("Cache-Control", "max-age=31536000, immutable")
                    self.end_headers()
                    shutil.copyfileobj(source, self.wfile, length=128 * 1024)
                except ConnectionError:
                    # The browser cancelled an image request or left the gallery.
                    return
            return

        self.send_json(404, {"error": "not found"})

    def do_POST(self):
        url = urlsplit(self.path)
        if url.path == "/upload":
            # Store a user image next to the renders so it can serve as an
            # img2img init (same id namespace and validation as job outputs).
            try:
                length = int(self.headers.get("Content-Length", "0"))
            except ValueError:
                length = 0
            if length <= 0 or length > 25 * 1024 * 1024:
                self.send_json(400, {"error": "image required (max 25MB)"})
                return
            data = self.rfile.read(length)
            try:
                from PIL import Image, ImageOps

                img = Image.open(BytesIO(data))
                img = ImageOps.exif_transpose(img).convert("RGB")
            except ImportError as exc:
                print(f"Image upload: could not load the image decoder: {exc}", flush=True)
                self.send_json(500, {"error": "The backend could not load Pillow. Check the backend Python environment."})
                return
            except Exception:
                self.send_json(400, {"error": "not a decodable image"})
                return
            image_id = uuid.uuid4().hex[:12]
            try:
                library.store_upload(OUTPUT_DIR, img, image_id, draft=parse_qs(url.query).get("draft") == ["1"])
            except OSError:
                self.send_json(500, {"error": "Could not save the upload. Check the output folder and free space."})
                return
            self.send_json(200, {"image_id": image_id, "width": img.width, "height": img.height})
            return

        image_routes = ("/upscale", "/expand", "/variations")
        if self.path not in ("/models/thinking", "/stop", "/branch", "/generate", "/edit", "/chat", "/regenerate", *image_routes):
            self.send_json(404, {"error": "not found"})
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length) or b"{}")
        except (ValueError, json.JSONDecodeError):
            self.send_json(400, {"error": "invalid JSON body"})
            return

        if not isinstance(body, dict):
            self.send_json(400, {"error": "expected an object"})
            return
        branch_origin = body.get("branch_origin")
        if self.path in ("/chat", "/edit") and "retry_of" in body:
            try:
                self.queue_jobs([retry_render(body, editing=self.path == "/edit")], None)
            except ValueError as err:
                self.send_json(400, {"error": str(err)})
            return
        pinned = self.path == "/chat" and body.get("init_image") is not None
        if branch_origin is not None and self.path not in ("/edit", "/expand") and not pinned:
            self.send_json(400, {"error": "Choose an image to branch from."})
            return
        if self.path == "/models/thinking":
            if self.headers.get("Content-Type", "").split(";")[0].strip().lower() != "application/json":
                self.send_json(415, {"error": "Use a JSON request."})
                return
            try:
                self.send_json(200, optional_models.thinking.change(body.get("action")))
            except (ValueError, OSError) as exc:
                self.send_json(409, {"error": str(exc)})
            return
        level = body.get("effort", effort.DEFAULT)
        # The platform sets the runtime: MLX on Apple Silicon with macOS 14 or newer, ComfyUI elsewhere.
        renderer = body.get("renderer", engine46.runtime())
        if level not in effort.LEVELS or renderer not in ("comfy", "mlx"):
            self.send_json(400, {"error": "Invalid effort or renderer."})
            return
        if renderer != engine46.runtime():
            self.send_json(400, {"error": "MLX is unavailable. Select the standard renderer." if renderer == "mlx"
                                 else "This Mac renders with MLX. The standard renderer is not installed."})
            return
        if self.path == "/stop":
            self.send_json(200, {"stopped": stop_job(body.get("job"))})
            return
        if self.path == "/branch":
            try:
                self.send_json(201, create_branch(body))
            except ValueError as err:
                self.send_json(400, {"error": str(err)})
            except OSError:
                self.send_json(500, {"error": "Could not save the branch."})
            return
        if self.path in image_routes:
            try:
                if self.path == "/upscale":
                    validate_parent(body.get("parent"))
                if self.path != "/upscale" and not engine46.available():
                    raise ValueError("Run Install in Pinokio to enable image generation.")
                batch = image_actions.requests_for(OUTPUT_DIR, self.path, body)
            except (ValueError, OSError) as err:
                self.send_json(400, {"error": str(err)})
                return
            if self.path == "/variations" or batch[0].get("upscale_mode") == "creative":
                for item in batch:
                    item.update(effort=level, renderer=renderer)
            self.queue_jobs(batch, branch_origin)
            return
        editing = self.path == "/edit"
        chatting = self.path == "/chat"
        freedom = body.get("creative_freedom", creative_freedom.DEFAULT)
        if freedom not in creative_freedom.LEVELS:
            self.send_json(400, {"error": "Creative freedom must be low or high."})
            return
        if self.path == "/regenerate":
            try:
                body = regeneration_request(body.get("image_id"), freedom, body.get("parent"))
            except ValueError as err:
                self.send_json(400, {"error": str(err)})
                return
        instruction = body.get("instruction")
        if not isinstance(instruction, str) or not instruction.strip():
            self.send_json(400, {"error": "A prompt is required."})
            return
        base = body.get("init_image")
        selection = body.get("selection")
        extras = body.get("reference_images", [])
        if not isinstance(extras, list) or len(extras) + int(bool(base)) > engine46.MAX_REFERENCES:
            self.send_json(400, {"error": f"Supply up to {engine46.MAX_REFERENCES - 1} additional references as a list."})
            return
        if chatting:
            mode = body.get("mode", "auto")
            if (mode not in conversation.MODES or (selection is not None and not pinned)
                    or (pinned and (not base or mode == "generate"))
                    or len(instruction) > 16000):
                self.send_json(400, {"error": "Check the chat mode, edit target and message length (max 16,000 characters)."})
                return
        elif (editing and not base) or (not editing and (base or extras or selection is not None)):
            self.send_json(400, {"error": "Use /edit with a base image, or /generate with a text prompt."})
            return
        for image in ([base] if base else []) + extras:
            if not isinstance(image, str) or not re.fullmatch(r"[a-f0-9]{12}\.png", image):
                self.send_json(400, {"error": "Reference image not found."})
                return
            with jobs_lock:
                source = jobs.get(image[:-4])
                pending_base = image == base and source and source["status"] in ("queued", "running")
                source_failed = source and source["status"] == "error"
            if source_failed or (not pending_base and not os.path.isfile(os.path.join(OUTPUT_DIR, image))):
                self.send_json(400, {"error": "Reference image not found."})
                return
        if not engine46.available():
            self.send_json(503, {"error": "Ideogram 4.6 is not fully installed. Run Install in Pinokio."})
            return
        lora = body.get("lora")
        if lora is not None and (not isinstance(lora, str) or lora not in engine46.available_loras()):
            self.send_json(400, {"error": "Unknown diffusion LoRA. Refresh the adapter list."})
            return
        seed = body.get("seed", time.time_ns() % 2**48)
        if type(seed) is not int or not 0 <= seed < 2**63:
            self.send_json(400, {"error": "Invalid seed."})
            return
        size = body.get("edit_size", "auto")
        if size not in engine46.EDIT_SIZES:
            self.send_json(400, {"error": "Unknown output size."})
            return
        if editing or pinned:
            # A queued parent may not have pixels yet. The worker measures
            # the finished source when this edit reaches the front of the queue.
            width = height = None
            source_path = os.path.join(OUTPUT_DIR, base)
            if selection is not None:
                from PIL import Image
                from selection import read_selection
                if not os.path.isfile(source_path):
                    self.send_json(400, {"error": "Wait for the image to finish before selecting an area."})
                    return
                try:
                    with Image.open(source_path) as image:
                        width, height = image.size
                        bounds, _ = read_selection(selection, image.size)
                    size = "original"
                except (OSError, ValueError) as err:
                    self.send_json(400, {"error": str(err)})
                    return
            elif editing and size in ("auto", "original") and os.path.isfile(source_path):
                try:
                    width, height = engine46.canvas(source_path, size)
                except (OSError, ValueError) as err:
                    self.send_json(400, {"error": str(err)})
                    return
        else:
            width, height = body.get("width", 1024), body.get("height", 1024)
            if any(type(edge) is not int or not 256 <= edge <= 4096 or edge % 16 for edge in (width, height)):
                self.send_json(400, {"error": "Dimensions must be multiples of 16 between 256 and 4096."})
                return
            if max(width, height) > 6 * min(width, height):
                self.send_json(400, {"error": "The maximum aspect ratio is 6:1."})
                return
        meta = body.get("meta") if isinstance(body.get("meta"), dict) else {}
        meta.setdefault("message", instruction)
        # Saved results already have a slot even after a text reply.
        def uploaded(name):
            return name[:-4] not in jobs and not (Path(OUTPUT_DIR) / (name[:-4] + ".json")).is_file()

        if editing:
            attachments = [name for name in extras if uploaded(name)]
            if uploaded(base):
                attachments.insert(0, base)
            else:
                if not meta.get("parent"):
                    meta["parent"] = base[:-4]
                meta["first_number"] = 2
            meta["attachments"] = attachments
        if chatting:
            parent = meta.get("parent")
            if not parent and pinned and not uploaded(base):
                parent = base[:-4]
            try:
                validate_parent(parent)
            except ValueError as err:
                self.send_json(400, {"error": str(err)})
                return
            meta = {"message": instruction, "parent": parent, "attachments": extras}
            composition = body.get("composition")
            if composition is not None:
                layout = (body.get("meta") or {}).get("layout")
                if (mode not in ("auto", "generate") or base or extras
                        or not isinstance(composition, dict) or not isinstance(layout, dict)
                        or not isinstance(composition.get("elements"), list) or not composition["elements"]):
                    self.send_json(400, {"error": "Invalid layout for this request."})
                    return
                meta["layout"] = layout
        stages = (conversation.stages(level) if chatting else
                  engine46.render_stages(instruction, editing))
        settings = {
            "stages": stages, "requested_freedom": freedom, "effort": level, "renderer": renderer,
            "action": "pending" if chatting else ("edit" if editing else "generate"),
            "instruction": instruction, "edit_size": size,
            "width": width, "height": height, "seed": seed,
            "meta": meta, "init_image": base, "reference_images": extras, "selection": selection,
            "lora": lora,
        }
        if chatting:
            settings.update(mode=mode, pinned=base, composition=composition)
        elif editing and not engine46.has_caption(instruction, True):
            # The API provides the action and ordered pictures, just like a pinned explicit edit.
            settings.update(mode="edit", pinned=base)
        if selection is not None:
            settings.update(edit_method="selection", selection_bounds=bounds)
        if level == "thinking" and chatting and mode in ("auto", "chat"):
            try:
                optional_models.thinking.acquire()
            except ValueError as exc:
                self.send_json(409, {"error": str(exc)})
                return
            settings["thinking_reserved"] = True
        self.queue_jobs([settings], branch_origin)

    def queue_jobs(self, batch, branch_origin):
        try:
            accepted = enqueue(batch, branch_origin=branch_origin)
        except Exception as err:
            if batch[0].get("thinking_reserved"):
                optional_models.thinking.release()
            if isinstance(err, ValueError):
                self.send_json(400, {"error": str(err)})
                return
            if isinstance(err, OSError):
                self.send_json(500, {"error": "Could not save this request."})
                return
            raise
        self.send_json(200, accepted)


def main():
    # Renderer diagnostics can contain Unicode even on legacy Windows consoles.
    sys.stdout.reconfigure(errors="backslashreplace")
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=8189)
    parser.add_argument("--host", default="127.0.0.1")
    args = parser.parse_args()

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    library.expire_drafts(OUTPUT_DIR)
    engine46.USER_LORAS.mkdir(parents=True, exist_ok=True)
    optional_models.thinking.status()  # Start local verification on restart. Never downloads.
    threading.Thread(target=worker, daemon=True).start()

    server = ThreadingHTTPServer((args.host, args.port), Handler)
    print(f"ChatDiffusion backend (Ideogram 4.6) running at http://{args.host}:{server.server_address[1]}", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
