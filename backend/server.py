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
import reply_actions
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
              "image", "init_image", "reference_image", "reference_images", "lora", "edit_size", "edit_method", "duration_ms", "error",
              "effort", "steps", "renderer", "upscale_mode", "model",
              "error_code", "retry", "canvas", "decision", "action", "reply", "offer", "choices", "creative_freedom", "factor", "expansion", "selection_bounds", "engine")
    item = {key: job[key] for key in fields if key in job}
    item.update(can_vary=image_actions.can_vary(job), canvas_pending=job["status"] in ("queued", "running"))
    if job["status"] == "done" and job.get("action") == "chat":
        item["suggested_actions"] = reply_actions.suggestions(job)
    return item


def enqueue(batch):
    for settings in batch:
        library.keep_uploads(OUTPUT_DIR, [settings.get("init_image"), *settings.get("reference_images", [])])
    accepted = []
    with jobs_lock:
        for settings in batch:
            job_id = uuid.uuid4().hex[:12]
            job = {
                "id": job_id, "created": time.time(),
                "status": "queued", "progress": {"value": 0, "max": 0},
                "requested_freedom": creative_freedom.DEFAULT, "selection": None, **settings,
            }
            _publish_locked(job)
            accepted.append(public_job(job))
            job_queue.put(job_id)
    response = {"job_id": accepted[0]["id"], "item": accepted[0]}
    if len(accepted) > 1:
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


def recent_edit_requests(image_id):
    """Read only the selected version's ancestors, oldest request first."""
    requests = []
    for item in conversation.ancestors(OUTPUT_DIR, image_id, image_lineage=True):
        if not item.get("image"):
            continue
        meta = item.get("meta") or {}
        message = meta.get("render_prompt") or meta.get("message")
        if isinstance(message, str) and message.strip():
            if message.lstrip().startswith("{"):
                caption = item.get("instruction_caption") or item.get("caption") or {}
                if isinstance(caption, dict):
                    message = caption.get("high_level_instruction") or caption.get("high_level_description") or message
            requests.append(str(message)[:512])
        if len(requests) == 6:
            break
    return list(reversed(requests))


def create_branch(body):
    """Publish a history link to all tabs without starting an inference job."""
    meta = conversation.branch_meta(OUTPUT_DIR, body.get("source"), body.get("side", "assistant"), body.get("origin"))
    entry = dict(id=uuid.uuid4().hex[:12], created=time.time(), action="branch", status="done", meta=meta)
    entry["canvas"] = library.canvas(entry, lambda key: library.load(OUTPUT_DIR, key),
                                     lambda key: (Path(OUTPUT_DIR) / (key + ".png")).is_file())
    library.save(OUTPUT_DIR, entry)
    with jobs_lock:
        _publish_locked(dict(entry))
    return {"item": entry}


def finish(job, started, **result):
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


def worker():
    session = InferenceSession()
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

    try:
        update_job(job, status="running", phase="loading_model", started_at=time.time())

        def on_progress(step, total):
            progress = {"value": step, "max": total}
            if total == 0:
                progress["unit"] = "tokens"
            update_job(job, progress=progress)

        def on_phase(phase):
            record_phase()
            update_job(job, phase=phase, progress={"value": 0, "max": 0})

        reply = prepare_turn(job, session, on_phase) if "mode" in job else None
        if reply is None:
            reply = render_job(job, session, on_progress, on_phase)
        finish(job, started, **reply)
    except Exception as err:
        update_job(job, status="error", **describe_failure(job, err, OUTPUT_DIR))
    finally:
        record_phase()
        print(json.dumps({
            "job": job["id"], "status": job["status"], "mode": job.get("mode"),
            "decision": job.get("decision"), "action": job.get("action"),
            "engine": job.get("engine"), "upscale_mode": job.get("upscale_mode"), "factor": job.get("factor"),
            "offer": job.get("offer"), "choice_count": len(job.get("choices") or []),
            "action_check_error": job.get("action_check_error"),
            "images": int(bool(job.get("init_image"))) + len(job.get("reference_images") or []),
            "elapsed_ms": round((time.monotonic() - started) * 1000),
            "last_phase": job["phase"], "phase_ms": phase_ms, "error_code": job.get("error_code"),
        }), file=sys.stderr, flush=True)
        job.pop("selection", None)
        if job.pop("thinking_reserved", False):
            optional_models.thinking.release()


def prepare_turn(job, session, on_phase):
    """Complete a text reply or bind the render settings to this same job."""
    request = conversation.context(OUTPUT_DIR, job)
    if request["active"] and request["attachments"]:
        update_job(job, meta=dict(job["meta"], first_number=2))
    try:
        result = session.request(request, on_phase=on_phase,
                                 on_text=lambda text: update_job(job, action="chat", reply=text))
    except InferenceError as exc:
        # The worker enters this phase only after sending the complete answer.
        if job.get("phase") != "actions" or not job.get("reply"):
            raise
        update_job(job, action_check_error=exc.code)
        result = dict(action="chat", decision=None, reply=job["reply"])
    update_job(job, decision=result.pop("decision"))
    if result["action"] == "chat":
        canvas = request["active"] or next(iter(request["attachments"]), None)
        update_job(job, canvas=canvas[:-4] if canvas else None)
        extra = {key: result.pop(key) for key in ("pending_instruction", "focus_refs", "offer_refs", "proposal") if key in result}
        if extra:
            update_job(job, meta=dict(job["meta"], **extra))
        return result
    files = result["images"]
    instruction = result.get("art_caption") or result["instruction"]
    meta = dict(job["meta"], edit=result["action"] == "edit", render_prompt=result["instruction"])
    if "style_reference" in result:
        meta["style_reference"] = result["style_reference"]
    on_phase("loading_model")
    update_job(job, action=result["action"], instruction=instruction, meta=meta,
               init_image=files[0] if files else None, reference_images=files[1:],
               reference_image=files[1] if len(files) > 1 else None,
               stages=engine46.render_stages(instruction, bool(files), job["requested_freedom"]))
    return None


def render_job(job, session, on_progress, on_phase):
    job_id = job["id"]
    base = job["init_image"]
    extras = job["reference_images"]
    compose = bool(base and job["action"] == "generate")
    if base:
        with jobs_lock:
            parent_job = jobs.get(base[:-4])
            failed = parent_job and parent_job["status"] == "error"
        base_path = os.path.join(OUTPUT_DIR, base)
        if failed or not os.path.isfile(base_path):
            raise ValueError("The source image did not finish. Select an earlier image or start a new creation.")
        if job.get("upscale_mode") == "natural":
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
                         expansion=job.get("expansion"), style=job["meta"].get("style_reference"))
    # Adapter injection and masked sampling rely on the full Comfy pipeline.
    renderer = ("comfy" if job["lora"] or job["selection"] is not None or job.get("expansion")
                else job.get("renderer", "comfy"))
    update_job(job, steps=steps, renderer=renderer)
    effective = engine46.generate(
        steps=steps, effort=level, backend=renderer,
        prompt=job["instruction"], width=job["width"], height=job["height"], seed=job["seed"],
        output_path=os.path.join(OUTPUT_DIR, job_id + ".png"),
        init_image=os.path.join(OUTPUT_DIR, base) if base else None,
        reference_images=[os.path.join(OUTPUT_DIR, name) for name in extras], lora=job["lora"],
        history=recent_edit_requests(base[:-4]) if base and job.get("edit_method") == "edit" and not job.get("variation") else None,
        selection=job["selection"], compose=compose, session=session, freedom=job["requested_freedom"],
        expansion=job.get("expansion"), upscale_factor=job.get("factor"),
        style_reference=job["meta"].get("style_reference") if "mode" in job or job.get("variation") else None,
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
        sidecar.update(reference_images=extras, reference_image=extras[0])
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
                                 "features": {"chat": ready, "branch": True, "text_to_image": ready, "native_edit": ready, "selection_edit": ready,
                                              "creative_freedom": creative_freedom.LEVELS, "efforts": effort.LEVELS,
                                              "mlx": engine46.mlx_available(),
                                              "upscale": [f for f in image_actions.NATURAL_MODELS if image_actions.upscale_ready(f)],
                                              "creative_upscale": [2, 4] if ready else [],
                                              "expand": ready, "variations": [2, 4] if ready else [],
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
                "action": job.get("action"), "reply": job.get("reply"), "choices": job.get("choices"),
                "offer": job.get("offer"), "stages": job.get("stages", []),
                "suggested_actions": job.get("suggested_actions", []),
                "status": job["status"],
                "phase": job.get("phase"),
                "progress": job.get("progress"),
                "image_url": job.get("image"),
                "width": job.get("width"),
                "height": job.get("height"),
                "edit_method": job.get("edit_method"),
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
                if entry.get("action") == "chat":
                    entry["suggested_actions"] = reply_actions.suggestions(entry)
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
        if self.path not in ("/models/thinking", "/branch", "/generate", "/edit", "/chat", "/regenerate", *image_routes):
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
        renderer = body.get("renderer", "comfy")
        if level not in effort.LEVELS or renderer not in ("comfy", "mlx"):
            self.send_json(400, {"error": "Invalid effort or renderer."})
            return
        if renderer == "mlx" and not engine46.mlx_available():
            self.send_json(400, {"error": "MLX is unavailable. Select the standard renderer."})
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
                if self.path != "/upscale" and not engine46.available():
                    raise ValueError("Run Install in Pinokio to enable image generation.")
                batch = image_actions.requests_for(OUTPUT_DIR, self.path, body)
            except (ValueError, OSError) as err:
                self.send_json(400, {"error": str(err)})
                return
            if self.path == "/variations" or batch[0].get("upscale_mode") == "creative":
                for item in batch:
                    item.update(effort=level, renderer=renderer)
            self.send_json(200, enqueue(batch))
            return
        editing = self.path == "/edit"
        chatting = self.path == "/chat"
        freedom = body.get("creative_freedom", creative_freedom.DEFAULT)
        if freedom not in creative_freedom.LEVELS:
            self.send_json(400, {"error": "Creative freedom must be low, medium or high."})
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
        legacy = body.get("reference_image")
        extras = body.get("reference_images", [legacy] if legacy else [])
        if not isinstance(extras, list) or len(extras) + int(bool(base)) > engine46.MAX_REFERENCES:
            self.send_json(400, {"error": f"Supply up to {engine46.MAX_REFERENCES - 1} additional references as a list."})
            return
        if legacy and "reference_images" in body:
            self.send_json(400, {"error": "Specify reference_images or reference_image only."})
            return
        if chatting:
            mode = body.get("mode", "auto")
            accept_offer = body.get("accept_offer", False)
            choice_id = body.get("choice_id")
            if choice_id is not None and (not isinstance(choice_id, str) or not library.ID.fullmatch(choice_id)
                                          or mode != "auto" or base or extras or accept_offer):
                self.send_json(400, {"error": "Choose one image from the original turn in Auto mode."})
                return
            if type(accept_offer) is not bool or (accept_offer and (mode not in ("edit", "generate") or base or extras)):
                self.send_json(400, {"error": "Accept a proposal using its original mode and references."})
                return
            if (mode not in conversation.MODES or selection is not None or (base and mode != "edit")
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
        size = body.get("edit_size", "original")
        if size == "auto":
            size = "original"
        if size not in engine46.EDIT_SIZES:
            self.send_json(400, {"error": "Unknown output size."})
            return
        if editing and body.get("edit_mode", "edit") not in ("edit", "auto"):
            self.send_json(400, {"error": "Image edits use the native reference editor. Omit edit_mode."})
            return
        if editing:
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
            elif size == "original" and os.path.isfile(source_path):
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
        if editing and conversation.branch_parent(OUTPUT_DIR, meta.get("parent")):
            # The inherited canvas already has an image number. Only newly
            # attached references should take additional slots in the history.
            if any(turn["id"] == base[:-4] for turn in conversation.ancestors(OUTPUT_DIR, meta["parent"])):
                meta.update(attachments=extras, first_number=2)
        if chatting:
            parent = meta.get("parent")
            if (accept_offer or choice_id is not None) and not parent:
                self.send_json(400, {"error": "Choose an action from a previous reply."})
                return
            if parent is not None:
                if not isinstance(parent, str) or not conversation.ID.fullmatch(parent):
                    self.send_json(400, {"error": "Invalid parent turn."})
                    return
                with jobs_lock:
                    known = parent in jobs and jobs[parent]["status"] != "error"
                if not known and not os.path.isfile(os.path.join(OUTPUT_DIR, parent + ".json")):
                    self.send_json(400, {"error": "Previous turn not found."})
                    return
            meta = {"message": instruction, "parent": parent, "attachments": extras}
        stages = (conversation.stages(level) if chatting else
                  engine46.render_stages(instruction, editing, freedom))
        settings = {
            "stages": stages, "requested_freedom": freedom, "effort": level, "renderer": renderer,
            "action": "pending" if chatting else ("edit" if editing else "generate"),
            "instruction": instruction, "edit_size": size,
            "width": width, "height": height, "seed": seed,
            "meta": meta, "init_image": base, "reference_images": extras, "selection": selection,
            "reference_image": extras[0] if extras else None, "lora": lora,
        }
        if chatting:
            settings.update(mode=mode, pinned=base, accept_offer=accept_offer, choice_id=choice_id)
        if selection is not None:
            settings.update(edit_method="selection", selection_bounds=bounds)
        if level == "thinking" and chatting and mode in ("auto", "chat"):
            try:
                optional_models.thinking.acquire()
            except ValueError as exc:
                self.send_json(409, {"error": str(exc)})
                return
            settings["thinking_reserved"] = True
        try:
            accepted = enqueue([settings])
        except Exception:
            if settings.get("thinking_reserved"):
                optional_models.thinking.release()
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
