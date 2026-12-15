import http from "node:http";
import fs from "node:fs";
import { pipeline } from "node:stream/promises";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { BackendClient } from "./src/backend.mjs";
import { layoutCaption } from "./src/layout-caption.mjs";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
// PORT=0 asks the OS for any free port; the bound port is printed.
const PORT = process.env.PORT !== undefined && process.env.PORT !== ""
  ? Number(process.env.PORT)
  : 8123;
const HOST = "127.0.0.1";

// The app is self-contained: with no configuration it talks to the backend
// at its default address. BACKEND_URL only overrides it when it is a
// well-formed http(s) URL — anything else (unset, empty, or a value a broken
// launcher failed to fill in) falls back to the default with a warning.
function resolveBackendUrl() {
  const fallback = "http://127.0.0.1:8189";
  const raw = (process.env.BACKEND_URL || "").trim();
  if (!raw) return fallback;
  try {
    const url = new URL(raw);
    if (url.protocol === "http:" || url.protocol === "https:") {
      return url.origin;
    }
  } catch {}
  console.warn(`Ignoring invalid BACKEND_URL ${JSON.stringify(raw)}; using ${fallback}`);
  return fallback;
}
const BACKEND_URL = resolveBackendUrl();
const BUILD = "53";
const backend = new BackendClient(BACKEND_URL);

function submit(body, route) {
  if (["/variations", "/upscale", "/expand"].includes(route)) return backend.submit(route, body);
  if (route === "/regenerate") {
    return backend.submit(route, {image_id: body?.image_id, parent: body?.parent, creative_freedom: body?.creative_freedom,
      effort: body?.effort, renderer: body?.renderer});
  }
  const editing = route === "/edit";
  const chat = route === "/chat";
  const message = typeof body?.message === "string" ? body.message.trim() : "";
  if (!message) throw new Error("Enter a prompt.");
  const validId = value => typeof value === "string" && /^[a-f0-9]{12}$/.test(value);
  if (body.accept_offer !== undefined && (!chat || typeof body.accept_offer !== "boolean" || body.layout))
    throw new Error("Only chat can accept a proposal.");
  if (body.choice_id !== undefined && (!chat || !validId(body.choice_id) || body.layout || body.accept_offer))
    throw new Error("Choose one image from the original reply.");
  const source = body.image_id;
  const parent = body.parent ?? null;
  const legacy = body.reference_image_id;
  if (legacy != null && !validId(legacy)) throw new Error("Invalid additional reference image ID.");
  if (legacy != null && body.reference_image_ids !== undefined) throw new Error("Specify only one reference list.");
  const references = body.reference_image_ids ?? (legacy && legacy !== source ? [legacy] : []);
  if (editing && !validId(source)) throw new Error("Select an image to edit.");
  if (chat && source != null && (!validId(source) || body.mode !== "edit")) throw new Error("Pin an image only in Edit mode.");
  if (parent !== null && !validId(parent)) throw new Error("Invalid parent image ID.");
  if (!Array.isArray(references) || !references.every(validId)) throw new Error("Invalid additional reference image ID.");
  if (route === "/generate" && (source || parent || references.length || body.selection != null)) throw new Error("Use /api/edit for reference images.");
  if (body.layout && (editing || source || references.length || body.selection != null ||
      chat && !["auto", "generate"].includes(body.mode ?? "auto"))) throw new Error("Layouts apply to new images.");
  const seed = body.seed ?? Math.floor(Math.random() * 2 ** 48);
  if (!Number.isSafeInteger(seed) || seed < 0) throw new Error("Invalid seed.");
  return backend.submit(body.layout ? "/generate" : route, {
    instruction: body.layout ? layoutCaption(message, body.layout) : message,
    mode: chat ? (body.mode ?? "auto") : undefined,
    accept_offer: chat ? body.accept_offer : undefined,
    choice_id: chat ? body.choice_id : undefined,
    creative_freedom: body.creative_freedom,
    effort: body.effort, renderer: body.renderer,
    lora: body.lora, seed, width: body.width, height: body.height,
    init_image: source ? source + ".png" : undefined,
    edit_mode: editing ? body.edit_mode : undefined,
    edit_size: editing || chat ? body.edit_size : undefined,
    selection: body.selection,
    reference_images: references.map(id => id + ".png"),
    meta: { message, parent, edit: editing, ...(body.layout ? {layout: body.layout} : {}) }
  });
}

async function generate(body, route, emit) {
  const started = Date.now();
  const {job_id, item} = await submit(body, route);
  const {seed} = item;
  const engine = item.engine || "ideogram4.6";
  emit({ type: "stage", job_id, stage: route === "/chat" ? "conversation" : "render",
    engine: route === "/chat" ? "qwen3-vl" : engine, editing: !!item.init_image, seed, stages: item.stages });
  const job = await backend.wait(job_id, {
    onText: text => emit({type: "text", text}),
    onPhase: (phase, stages) => {
      const text = phase === "queued" ? "Queued" : (stages || item.stages).find(stage => stage.id === phase)?.label;
      if (text) emit({ type: "note", phase, text });
    },
    onProgress: progress => emit({ type: "progress", ...progress })
  });
  if (job.action === "chat") {
    emit({type: "done", id: job_id, action: "chat", engine: job.engine || "qwen3-vl", reply: job.reply,
      effort: job.effort,
      canvas: job.canvas, decision: job.decision,
      choices: job.choices, offer: job.offer, suggested_actions: job.suggested_actions,
      duration_ms: Date.now() - started});
    return;
  }
  emit({
    type: "done", id: job_id, action: job.action, engine: job.engine || engine, canvas: job.canvas, decision: job.decision,
    upscale_mode: job.upscale_mode, factor: job.factor, model: job.model,
    effort: job.effort, steps: job.steps, renderer: job.renderer,
    image_id: path.posix.basename(job.image_url, ".png"),
    image_url: `/api/image?path=${encodeURIComponent(job.image_url)}`,
    seed, width: job.width, height: job.height, edit_method: job.edit_method,
    creative_freedom: job.creative_freedom ?? undefined, duration_ms: Date.now() - started
  });
}

async function readBody(req, binary = false) {
  if (!binary) req.setEncoding("utf8");
  const chunks = [];
  let size = 0;
  const limit = binary ? 25_000_000 : 1_000_000;
  for await (const chunk of req.iterator({ destroyOnReturn: false })) {
    size += chunk.length;
    if (size > limit) {
      // Drain the remaining request without buffering it so the caller gets a 413.
      req.resume();
      throw new RangeError(binary ? "Image too large (max 25 MB)." : "Request exceeds one million characters.");
    }
    chunks.push(chunk);
  }
  return binary ? Buffer.concat(chunks, size) : chunks.join("");
}

function sendJson(res, status, value) {
  const body = JSON.stringify(value);
  res.writeHead(status, { "Content-Type": "application/json" });
  res.end(body);
}

const assets = new Map([
  ...["/", "/index.html"].map(url => [url, [path.join(__dirname, "public", "index.html"), "text/html; charset=utf-8"]]),
  ...["layout", "selection", "gallery", "image-actions", "conversation-state", "job-queue", "effort"].map(name =>
    ["/" + name + ".js", [path.join(__dirname, "public", name + ".js"), "text/javascript; charset=utf-8"]]),
  ["/chatdiffusion.woff2", [path.join(__dirname, "public", "chatdiffusion.woff2"), "font/woff2"]],
  ["/favicon.ico", [path.join(__dirname, "..", "icon.png"), "image/png"]]
]);

const server = http.createServer(async (req, res) => {
  const url = new URL(req.url, `http://${req.headers.host || "localhost"}`);

  if (req.method === "GET" && assets.has(url.pathname)) {
    const [file, type] = assets.get(url.pathname);
    fs.readFile(file, (err, data) => {
      if (err) return res.writeHead(404).end();
      res.writeHead(200, {"Content-Type": type, "Cache-Control": "no-store"});
      res.end(data);
    });
    return;
  }

  if (req.method === "GET" && url.pathname === "/api/health") {
    res.setHeader("Cache-Control", "no-store");
    let backendStatus = "down";
    let backendEngine = null;
    let backendFeatures = null;
    try {
      const h = await backend.health();
      backendStatus = h.status === "ok" ? "ok" : "missing_weights";
      backendEngine = h.engine;
      backendFeatures = h.features || null;
    } catch {}
    sendJson(res, 200, {
      status: "ok",
      build: BUILD,
      model: "Ideogram 4.6 Dev",
      backend: backendStatus,
      backend_engine: backendEngine,
      backend_features: backendFeatures,
      backend_url: BACKEND_URL
    });
    return;
  }

  if (url.pathname === "/api/models/thinking" && ["GET", "POST"].includes(req.method)) {
    res.setHeader("Cache-Control", "no-store");
    try {
      if (req.method === "POST") {
        if (req.headers["content-type"]?.split(";")[0].trim().toLowerCase() !== "application/json" ||
            (req.headers["sec-fetch-site"] && req.headers["sec-fetch-site"] !== "same-origin")) {
          return sendJson(res, 403, {error: "Use a same-origin JSON request."});
        }
        const {action} = JSON.parse(await readBody(req)) ?? {};
        return sendJson(res, 200, await backend.submit("/models/thinking", {action}));
      }
      const upstream = await fetch(BACKEND_URL + "/models/thinking");
      return sendJson(res, upstream.status, await upstream.json());
    } catch (err) {
      return sendJson(res, err.status || (err instanceof SyntaxError ? 400 : 502), {error: err.message});
    }
  }

  if (req.method === "POST" && url.pathname === "/api/upload") {
    try {
      const body = await readBody(req, true);
      const upload = url.searchParams.get("draft") === "1" ? "/upload?draft=1" : "/upload";
      const fwd = await fetch(BACKEND_URL + upload, { method: "POST", body });
      sendJson(res, fwd.status, await fwd.json());
    } catch (err) {
      sendJson(res, err instanceof RangeError ? 413 : 502, { error: String(err.message || err) });
    }
    return;
  }

  if (req.method === "GET" && url.pathname === "/api/history") {
    res.setHeader("Cache-Control", "no-store");
    try {
      const items = (await backend.history()).map((e) => ({
        ...e,
        image_url: e.image ? `/api/image?path=${encodeURIComponent(e.image)}` : undefined
      }));
      sendJson(res, 200, { items });
    } catch (err) {
      sendJson(res, 502, { error: String(err?.message || err) });
    }
    return;
  }

  if (req.method === "GET" && url.pathname === "/api/jobs") {
    try {
      const after = url.searchParams.get("after") || "0";
      const upstream = await fetch(BACKEND_URL + "/jobs?after=" + encodeURIComponent(after));
      res.setHeader("Cache-Control", "no-store");
      sendJson(res, upstream.status, await upstream.json());
    } catch (err) {
      sendJson(res, 502, { error: String(err.message || err) });
    }
    return;
  }

  // Proxies finished images out of the backend so the browser only ever
  // talks to this server.
  if (req.method === "GET" && url.pathname === "/api/image") {
    try {
      const imagePath = url.searchParams.get("path") || "";
      if (!/^\/image\/[A-Za-z0-9._-]+\.png$/.test(imagePath)) {
        sendJson(res, 400, { error: "invalid image path" });
        return;
      }
      const preview = url.searchParams.get("thumbnail") === "1";
      const controller = new AbortController();
      res.once("close", () => {
        if (!res.writableFinished) controller.abort();
      });
      const upstream = await backend.fetchImage(imagePath + (preview ? "?thumbnail=1" : ""), {
        signal: controller.signal
      });
      const length = upstream.headers["content-length"];
      if (length !== undefined) res.setHeader("Content-Length", length);
      res.writeHead(200, {
        "Content-Type": upstream.headers["content-type"] || "image/png",
        "Cache-Control": "max-age=31536000, immutable"
      });
      await pipeline(upstream, res);
    } catch (err) {
      if (res.headersSent || res.destroyed) {
        res.destroy();
      } else {
        sendJson(res, 502, { error: String(err?.message || err) });
      }
    }
    return;
  }

  if (req.method === "POST" && ["/api/generate", "/api/edit", "/api/chat", "/api/regenerate", "/api/branch",
                              "/api/variations", "/api/upscale", "/api/expand"].includes(url.pathname)) {
    const route = url.pathname.slice(4);
    let body;
    try {
      body = JSON.parse(await readBody(req));
    } catch (err) {
      if (err instanceof RangeError) return sendJson(res, 413, {error: err.message});
      sendJson(res, 400, { error: "invalid JSON body" });
      return;
    }
    if (route === "/branch" || route === "/variations" || req.headers.prefer === "respond-async") {
      try {
        if (route === "/branch") sendJson(res, 201, await backend.submit(route, body));
        else sendJson(res, 202, await submit(body, route));
      } catch (err) {
        sendJson(res, err.status || (err.cause ? 502 : 400), {
          error: String(err.message || err), error_code: err.code, retry: err.retry
        });
      }
      return;
    }
    res.writeHead(200, {
      "Content-Type": "application/x-ndjson; charset=utf-8",
      "Cache-Control": "no-store",
      "X-Accel-Buffering": "no"
    });
    const emit = (event) => res.write(JSON.stringify(event) + "\n");
    try {
      await generate(body, route, emit);
    } catch (err) {
      emit({ type: "error", message: String(err?.message || err), error_code: err.code, retry: err.retry });
    }
    res.end();
    return;
  }

  sendJson(res, 404, { error: "not found" });
});

server.listen(PORT, HOST, () => {
  console.log(`ChatDiffusion running at http://${HOST}:${server.address().port}`);
});
