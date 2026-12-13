"""Local HTTP service for Ideogram 4.6 generation, editing and image history."""

import argparse
import json
import os
import queue
import re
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
import image_actions
from render_process import InferenceSession

OUTPUT_DIR = os.environ.get("IDEOGRAM_OUTPUT_DIR") or os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "outputs")

jobs = {}
jobs_lock = threading.Lock()
job_queue = queue.Queue()
job_revision = 0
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


def update_job(job, **changes):
    global job_revision
    with jobs_lock:
        job_revision += 1
        job.update(changes, revision=job_revision)


def public_job(job):
    fields = ("id", "created", "started_at", "stages", "status", "phase", "progress", "meta", "seed", "width", "height",
              "image", "init_image", "reference_image", "reference_images", "lora", "edit_size", "edit_method", "duration_ms", "error",
              "action", "reply", "offer", "choices", "creative_freedom", "factor", "expansion", "selection_bounds", "engine")
    return dict({key: job[key] for key in fields if key in job}, can_vary=image_actions.can_vary(job))


def enqueue(batch):
    global job_revision
    accepted = []
    with jobs_lock:
        for settings in batch:
            job_id = uuid.uuid4().hex[:12]
            job_revision += 1
            job = jobs[job_id] = {
                "id": job_id, "created": time.time(), "revision": job_revision,
                "status": "queued", "progress": {"value": 0, "max": 0},
                "requested_freedom": creative_freedom.DEFAULT, "selection": None, **settings,
            }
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


def save_entry(entry):
    filename = os.path.join(OUTPUT_DIR, entry["id"] + ".json")
    with open(filename + ".tmp", "w", encoding="utf-8") as f:
        json.dump(entry, f)
    os.replace(filename + ".tmp", filename)


def create_branch(body):
    """Publish a history link to all tabs without starting an inference job."""
    global job_revision
    meta = conversation.branch_meta(OUTPUT_DIR, body.get("source"), body.get("side", "assistant"), body.get("origin"))
    entry = dict(id=uuid.uuid4().hex[:12], created=time.time(), action="branch", status="done", meta=meta)
    save_entry(entry)
    with jobs_lock:
        job_revision += 1
        jobs[entry["id"]] = dict(entry, revision=job_revision)
    return {"item": entry}


def finish(job, started, **result):
    duration = round((time.monotonic() - started) * 1000)
    engine = {"chat": "qwen3-vl", "upscale": "realesrgan"}.get(result.get("action"), "ideogram4.6")
    entry = dict(id=job["id"], created=job["created"], duration_ms=duration, meta=job["meta"],
                 engine=engine, **result)
    save_entry(entry)
    update_job(job, status="done", **entry)


def worker():
    session = InferenceSession()
    while True:
        try:
            job_id = job_queue.get(timeout=300)
        except queue.Empty:
            session.close()
            continue
        job = jobs[job_id]
        try:
            started = time.monotonic()
            update_job(job, status="running", phase="loading_model", started_at=time.time())

            def on_progress(step, total):
                progress = {"value": step, "max": total}
                if total == 0:
                    progress["unit"] = "tokens"
                update_job(job, progress=progress)

            def on_phase(phase):
                update_job(job, phase=phase, progress={"value": 0, "max": 0})

            if "mode" in job:
                request = conversation.context(OUTPUT_DIR, job)
                if request["active"] and request["attachments"]:
                    update_job(job, meta=dict(job["meta"], first_number=2))
                result = session.request(request, on_phase=on_phase,
                                         on_text=lambda text: update_job(job, action="chat", reply=text))
                if result["action"] == "chat":
                    extra = {key: result.pop(key) for key in ("pending_instruction", "offer_refs") if key in result}
                    if extra:
                        update_job(job, meta=dict(job["meta"], **extra))
                    finish(job, started, **result)
                    continue
                files = result["images"]
                instruction = result.get("art_caption") or result["instruction"]
                meta = dict(job["meta"], edit=result["action"] == "edit", render_prompt=result["instruction"])
                if "style_reference" in result:
                    meta["style_reference"] = result["style_reference"]
                update_job(job, action=result["action"], instruction=instruction, meta=meta,
                           init_image=files[0] if files else None, reference_images=files[1:],
                           reference_image=files[1] if len(files) > 1 else None,
                           phase="loading_model", stages=engine46.render_stages(instruction, bool(files), job["requested_freedom"]))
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
                if job["action"] == "upscale":
                    session.close()
                    result = session.request(dict(operation="upscale", reference=base_path, factor=job["factor"],
                                                  output=os.path.join(OUTPUT_DIR, job_id + ".png")),
                                             on_progress=on_progress, on_phase=on_phase)
                    finish(job, started, action="upscale", edit_method="upscale", init_image=base,
                           factor=job["factor"], width=job["width"], height=job["height"],
                           image=f"/image/{job_id}.png", **result)
                    continue
                if compose:
                    update_job(job, edit_method="compose")
                elif job["selection"] is None and not job.get("expansion") and not job.get("variation"):
                    width, height = engine46.canvas(base_path, job["edit_size"])
                    update_job(job, width=width, height=height, edit_method="edit")
            elif not engine46.has_caption(job["instruction"], False):
                update_job(job, creative_freedom=job["requested_freedom"])
            effective = engine46.generate(
                prompt=job["instruction"], width=job["width"], height=job["height"], seed=job["seed"],
                output_path=os.path.join(OUTPUT_DIR, job_id + ".png"),
                init_image=os.path.join(OUTPUT_DIR, base) if base else None,
                reference_images=[os.path.join(OUTPUT_DIR, name) for name in extras], lora=job["lora"],
                history=recent_edit_requests(base[:-4]) if base and job.get("edit_method") == "edit" and not job.get("variation") else None,
                selection=job["selection"], compose=compose, session=session, freedom=job["requested_freedom"],
                expansion=job.get("expansion"),
                style_reference=job["meta"].get("style_reference") if "mode" in job or job.get("variation") else None,
                on_progress=on_progress, on_phase=on_phase,
            )
            image = f"/image/{job_id}.png"
            sidecar = {
                "image": image, "action": job["action"],
                "width": job["width"], "height": job["height"], "seed": job["seed"],
                "preset": engine46.PRESET, "caption": None if "instruction_caption" in effective else effective,
            }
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
            finish(job, started, **sidecar)
        except Exception as err:
            detail = str(err)
            if job["init_image"] and ("out of memory" in detail.lower() or "allocation on device" in detail.lower()):
                detail = (f"The {job['width']} × {job['height']} edit with "
                          f"{1 + len(job['reference_images'])} image(s) ran out of memory. "
                          f"Choose a smaller output size or remove a reference. {detail}")
            update_job(job, status="error", error=detail)
        finally:
            job.pop("selection", None)
            job_queue.task_done()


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
                snapshot = {"instance": queue_instance, "cursor": job_revision,
                            "items": [public_job(job) for job in jobs.values() if job["revision"] > after]}
            self.send_json(200, snapshot)
            return
        if self.path == "/health":
            ready = engine46.available()
            self.send_json(200, {"status": "ok" if ready else "missing_weights", "engine": "ideogram4.6",
                                 "features": {"chat": ready, "branch": True, "text_to_image": ready, "native_edit": ready, "selection_edit": ready,
                                              "creative_freedom": creative_freedom.LEVELS,
                                              "upscale": [2, 4] if image_actions.MODEL.is_file() else [],
                                              "expand": ready, "variations": [2, 4] if ready else [],
                                              "max_references": engine46.MAX_REFERENCES, "loras": sorted(engine46.available_loras())}})
            return

        if self.path.startswith("/job/"):
            job_id = self.path[len("/job/"):]
            with jobs_lock:
                job = jobs.get(job_id)
            if job is None or job.get("action") == "branch":
                self.send_json(404, {"error": "unknown job"})
                return
            self.send_json(200, {
                "action": job.get("action"), "reply": job.get("reply"), "choices": job.get("choices"),
                "offer": job.get("offer"), "stages": job["stages"],
                "status": job["status"],
                "phase": job.get("phase"),
                "progress": job["progress"],
                "image_url": job.get("image"),
                "width": job["width"],
                "height": job["height"],
                "edit_method": job.get("edit_method"),
                "creative_freedom": job.get("creative_freedom"),
                "error": job.get("error"),
            })
            return

        if self.path == "/history":
            items = []
            for fn in os.listdir(OUTPUT_DIR):
                if not fn.endswith(".json"):
                    continue
                try:
                    with open(os.path.join(OUTPUT_DIR, fn)) as f:
                        entry = json.load(f)
                    if (entry.get("action") == "branch" or (entry.get("action") == "chat" and entry.get("reply"))
                            or os.path.isfile(os.path.join(OUTPUT_DIR, f"{entry.get('id')}.png"))):
                        if "creative_freedom" not in entry and text_source(entry):
                            # Pre-selector text renders used both Magic Prompt passes.
                            entry["creative_freedom"] = "high"
                        entry["can_vary"] = image_actions.can_vary(entry)
                        items.append(entry)
                except (OSError, json.JSONDecodeError, AttributeError):
                    continue
            items.sort(key=lambda e: e.get("created", 0), reverse=True)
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
                else:
                    with open(path, "rb") as f:
                        data = f.read()
            except (OSError, ValueError):
                self.send_json(404, {"error": "image unavailable"})
                return
            self.send_response(200)
            self.send_header("Content-Type", "image/jpeg" if preview else "image/png")
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "max-age=31536000, immutable")
            self.end_headers()
            self.wfile.write(data)
            return

        self.send_json(404, {"error": "not found"})

    def do_POST(self):
        if self.path == "/upload":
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
            os.makedirs(OUTPUT_DIR, exist_ok=True)
            img.save(os.path.join(OUTPUT_DIR, f"{image_id}.png"))
            self.send_json(200, {"image_id": image_id, "width": img.width, "height": img.height})
            return

        image_routes = ("/upscale", "/expand", "/variations")
        if self.path not in ("/branch", "/generate", "/edit", "/chat", "/regenerate", *image_routes):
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
        if lora is not None and lora not in engine46.available_loras():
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
        stages = conversation.STAGES if chatting else engine46.render_stages(instruction, editing, freedom)
        settings = {
            "stages": stages, "requested_freedom": freedom,
            "action": "pending" if chatting else ("edit" if editing else "generate"),
            "instruction": instruction, "edit_size": size,
            "width": width, "height": height, "seed": seed,
            "meta": meta, "init_image": base, "reference_images": extras, "selection": selection,
            "reference_image": extras[0] if extras else None, "lora": lora,
        }
        if chatting:
            settings.update(mode=mode, pinned=base)
        if selection is not None:
            settings.update(edit_method="selection", selection_bounds=bounds)
        self.send_json(200, enqueue([settings]))


def main():
    # Renderer diagnostics can contain Unicode even on legacy Windows consoles.
    sys.stdout.reconfigure(errors="backslashreplace")
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=8189)
    parser.add_argument("--host", default="127.0.0.1")
    args = parser.parse_args()

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    engine46.USER_LORAS.mkdir(parents=True, exist_ok=True)
    threading.Thread(target=worker, daemon=True).start()

    server = ThreadingHTTPServer((args.host, args.port), Handler)
    print(f"ChatDiffusion backend (Ideogram 4.6) running at http://{args.host}:{server.server_address[1]}", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
