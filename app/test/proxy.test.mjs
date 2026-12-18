import assert from "node:assert/strict";
import {spawn} from "node:child_process";
import {once} from "node:events";
import {createServer, get} from "node:http";
import {createInterface} from "node:readline";
import {buffer} from "node:stream/consumers";
import {after, before, test} from "node:test";
import {setTimeout as delay} from "node:timers/promises";
import {fileURLToPath} from "node:url";

// Real HTTP in both directions, with an in-memory renderer and no model files.
const parent = "abcdef123456";
const id = "0123456789ab";
const bytes = Buffer.from([0x89, 0x50, 0x4e, 0x47, 0, 255]);
// This response size reproduced the paused-parser crash on Windows with Node 24.22.3.
const largeImage = Buffer.alloc(475_062, 0x7f);
const failure = {
  error:"Render failed", error_code:"out_of_memory",
  retry:{width:512, height:512, changes:{width:512, height:512}}
};
const submissions = [], uploads = [];
const streams = new Map();
const renderer = createServer(async (req, res) => {
  const json = (status, data) => {
    res.writeHead(status, {"Content-Type":"application/json"});
    res.end(JSON.stringify(data));
  };
  if (req.url === "/health") return json(200, {status:"ok"});
  if (req.url === "/models/thinking") {
    if (req.method === "GET") return json(200, {state:"missing"});
    let body = "";
    for await (const chunk of req) body += chunk;
    return json(200, JSON.parse(body));
  }
  if (req.url.startsWith("/upload")) {
    const chunks = [];
    for await (const chunk of req) chunks.push(chunk);
    uploads.push({url:req.url, bytes:Buffer.concat(chunks)});
    return json(201, {image_id:id});
  }
  if (req.url === "/upscale") {
    let body = "";
    for await (const chunk of req) body += chunk;
    const {upscale_mode="natural",factor} = JSON.parse(body);
    const engine = upscale_mode === "natural" ? "swinir" : "ideogram4.6";
    return json(200,{job_id:engine,item:{engine,factor,upscale_mode}});
  }
  if (["/job/swinir","/job/ideogram4.6"].includes(req.url)) {
    const engine = req.url.slice(5);
    return json(200,{engine,status:"done",action:"upscale",image_url:"/image/"+id+".png",
      factor:2,upscale_mode:engine==="swinir"?"natural":"creative"});
  }
  if (req.url === "/variations") {
    let body = "";
    for await (const chunk of req) body += chunk;
    const payload = JSON.parse(body);
    submissions.push(payload);
    return json(200, {job_id:id, item:{id, seed:payload.seed, status:"queued"}});
  }
  if (req.url === "/chat" || req.url === "/edit") {
    let body = "";
    for await (const chunk of req) body += chunk;
    const request = JSON.parse(body);
    submissions.push(request);
    if (request.instruction === "invalid") {
      return json(422, {error:"Invalid proposal", error_code:"invalid_request", retry:failure.retry});
    }
    const jobId = request.instruction === "Why?" ? parent : id;
    return json(202, {job_id:jobId, item:{id:jobId, seed:42, stages:[], status:"queued", canvas_pending:true}});
  }
  if (req.url === "/job/" + parent) return json(200, {
    status:"done", action:"chat", reply:"It reduces contrast."
  });
  if (req.url === "/job/" + id) return json(200, {status:"error", ...failure});
  if (req.url === "/jobs?after=6") {
    return json(200, {cursor:7, instance:"test", items:[{id, status:"error", ...failure}]});
  }
  if (req.url === "/history") return json(200, {items:[{id, action:"chat", reply:"done", canvas:parent}]});
  if (req.url === "/image/preview.png?thumbnail=1") {
    res.writeHead(200, {"Content-Type":"image/webp"});
    return res.end(bytes);
  }
  if (req.url === "/image/large.png") {
    // The Python renderer closes its HTTP connection after sending each image.
    res.writeHead(200, {"Content-Type":"image/png", "Content-Length":largeImage.length, Connection:"close"});
    return res.end(largeImage);
  }
  if (["/image/interrupted.png", "/image/cancelled.png"].includes(req.url)) {
    // Leave the stream open until the caller has actually received the first bytes.
    streams.set(req.url, res);
    res.writeHead(200, {"Content-Type":"image/png", "Content-Length":bytes.length * 2});
    res.write(bytes);
    return;
  }
  json(404, {error:"Unknown fixture"});
});

let child, origin;
before(async () => {
  renderer.listen(0, "127.0.0.1");
  await once(renderer, "listening");
  const backend = "http://127.0.0.1:" + renderer.address().port;
  child = spawn(process.execPath, [fileURLToPath(new URL("../server.mjs", import.meta.url))], {
    windowsHide:true, stdio:["ignore", "pipe", "inherit"],
    env:{...process.env, PORT:"0", BACKEND_URL:backend}
  });
  const output = createInterface({input:child.stdout});
  const ready = once(output, "line", {signal:AbortSignal.timeout(10000)});
  await once(child, "spawn");
  const [line] = await ready;
  origin = line.match(/http:\/\/127\.0\.0\.1:\d+/)?.[0];
  assert.ok(origin, line);
});

after(async () => {
  if (child?.pid && child.exitCode === null && child.signalCode === null) {
    const exited = once(child, "exit");
    child.kill();
    await exited;
  }
  renderer.close();
  renderer.closeAllConnections();
});

function request(path, options = {}) {
  return fetch(origin + path, {signal:AbortSignal.timeout(5000), ...options});
}

function submit(body, respondAsync = true, route = "chat") {
  const headers = {"Content-Type":"application/json"};
  if (respondAsync) headers.Prefer = "respond-async";
  return request("/api/" + route, {method:"POST", headers, body:JSON.stringify(body)});
}

test("the page loads both state modules from the local proxy", async () => {
  const page = await (await request("/")).text();
  for (const path of ["/conversation-state.js", "/job-queue.js", "/effort.js"]) {
    assert.ok(page.includes(path));
    const script = await request(path);
    assert.equal(script.status, 200);
    assert.match(script.headers.get("content-type"), /javascript/);
    assert.ok((await script.text()).length);
  }
});

test("the model endpoint forwards only JSON actions and effort stays independent of intent", async () => {
  const route = "/api/models/thinking";
  assert.equal((await (await request(route)).json()).state, "missing");
  const invalid = await request(route, {method:"POST", body:'{"action":"remove"}'});
  assert.equal(invalid.status, 403);
  const result = await submit({action:"pause", url:"ignored"}, true, "models/thinking");
  assert.deepEqual(await result.json(), {action:"pause"});
  const chat = await submit({message:"Hello", effort:"thinking", renderer:"comfy"});
  assert.equal(chat.status, 202);
  assert.equal(submissions.at(-1).mode, "auto");
  assert.equal(submissions.at(-1).effort, "thinking");
  assert.equal(submissions.at(-1).renderer, "comfy");
});

test("only browser drafts opt in to cleanup, preserving raw upload bytes", async () => {
  for (const suffix of ["", "?draft=1", "?draft=0"]) {
    const result = await request("/api/upload" + suffix, {method:"POST", body:bytes});
    assert.equal(result.status, 201);
    assert.equal((await result.json()).image_id, id);
    assert.deepEqual(uploads.at(-1), {url:suffix === "?draft=1" ? "/upload?draft=1" : "/upload", bytes});
  }
});

test("oversized requests get a readable 413 without reaching the renderer", async () => {
  const count = submissions.length;
  const response = await submit({message:"x".repeat(1_000_001)});
  assert.equal(response.status, 413);
  assert.match((await response.json()).error, /million/);
  assert.equal(submissions.length, count);
});

test("a fixed seed reaches both chat and single variations intact", async () => {
  for (const seed of [0, 234623407362418]) {
    const chat = await submit({message:"Draw a poster", seed});
    assert.equal(chat.status, 202);
    assert.equal(submissions.at(-1).seed, seed);
    const variation = await submit({image_id:id, count:1, seed}, true, "variations");
    assert.equal(variation.status, 202);
    assert.equal((await variation.json()).item.seed, seed);
    assert.deepEqual(submissions.at(-1), {image_id:id, count:1, seed});
  }
});

test("resolved retry IDs reach the backend for chat and explicit edits", async () => {
  for (const route of ["chat", "edit"]) {
    const response = await submit({message:"Darker", image_id:id, parent, retry_of:id}, true, route);
    assert.equal(response.status, 202);
    assert.equal(submissions.at(-1).retry_of, id);
  }
});

test("layout data accompanies the user's message through Auto, including discussion", async () => {
  const layout = {background:"gray",elements:[{type:"obj",bbox:[20,10,900,800],desc:"a vase"}]};
  for (const message of ["Only discuss composition.", "Make a picture."]) {
    const result = await submit({message, layout, mode:"auto"});
    assert.equal(result.status, 202);
    const sent = submissions.at(-1);
    assert.equal(sent.instruction, message);
    assert.equal(sent.mode, "auto");
    assert.deepEqual(sent.composition, layout);
  }
});

test("the image editor can pin a picture without forcing a render", async () => {
  const message = "Look at the result and explain what went wrong.";
  const response = await submit({message, image_id:id, parent, mode:"auto", seed:321});
  assert.ok(response.ok, await response.text());
  const request = submissions.at(-1);
  assert.equal(request.init_image, id + ".png");
  assert.equal(request.instruction, message);
  assert.equal(request.mode, "auto");
  assert.equal(request.meta.parent, parent);
  assert.equal(request.seed, 321);
});

test("a streamed follow-up ends with the saved reply", async () => {
  const result = await submit({message:"Why?"}, false);
  const events = (await result.text()).trim().split("\n").map(line => JSON.parse(line));
  assert.equal(events.find(event => event.type === "text").text, "It reduces contrast.");
  const done = events.at(-1);
  assert.equal(done.type, "done");
  assert.equal(done.reply, "It reduces contrast.");
});

test("async errors, queue snapshots and streamed failures preserve structured details", async () => {
  const rejected = await submit({message:"invalid"});
  assert.equal(rejected.status, 422);
  assert.deepEqual(await rejected.json(), {error:"Invalid proposal", error_code:"invalid_request", retry:failure.retry});
  const queue = await (await request("/api/jobs?after=6")).json();
  assert.deepEqual(queue.items, [{id, status:"error", ...failure}]);
  const history = await (await request("/api/history")).json();
  assert.equal(history.items[0].canvas, parent);
  const stream = await submit({message:"render"}, false);
  const events = (await stream.text()).trim().split("\n").map(JSON.parse);
  assert.equal(events[0].type, "stage");
  assert.deepEqual(events.at(-1), {
    type:"error", message:failure.error, error_code:failure.error_code, retry:failure.retry
  });
});

test("streamed upscale stages and results report the actual engine and method", async () => {
  for (const [mode, engine] of [["natural","swinir"],["creative","ideogram4.6"]]) {
    const response = await submit({image_id:id, factor:2, upscale_mode:mode}, false, "upscale");
    const [stage, done] = (await response.text()).trim().split("\n").map(JSON.parse);
    assert.equal(stage.engine, engine);
    assert.equal(done.engine, engine);
    assert.equal(done.upscale_mode, mode);
    assert.equal(done.factor, 2);
  }
});

test("a missing image returns a readable error before streaming starts", async () => {
  const response = await request("/api/image?path=/image/missing.png");
  assert.equal(response.status, 502);
  assert.match((await response.json()).error, /404/);
});

test("upstream image interruption closes the partial response and leaves the proxy available", async () => {
  const response = await request("/api/image?path=/image/interrupted.png");
  assert.equal(response.status, 200);
  const reader = response.body.getReader();
  assert.deepEqual(Buffer.from((await reader.read()).value), bytes);
  streams.get("/image/interrupted.png").destroy();
  await assert.rejects(reader.read(), {name:"TypeError"});
  const preview = await request("/api/image?path=/image/preview.png&thumbnail=1");
  assert.equal(preview.status, 200);
  assert.equal(preview.headers.get("content-type"), "image/webp");
  assert.deepEqual(Buffer.from(await preview.arrayBuffer()), bytes);
});

test("cancelling an image download releases the renderer stream", async () => {
  const response = await request("/api/image?path=/image/cancelled.png");
  const reader = response.body.getReader();
  assert.deepEqual(Buffer.from((await reader.read()).value), bytes);
  const closed = once(streams.get("/image/cancelled.png"), "close", {signal:AbortSignal.timeout(3000)});
  await reader.cancel();
  await closed;
  assert.equal((await (await request("/api/health")).json()).backend, "ok");
});

test("slow image downloads survive the renderer closing its connection", async () => {
  const download = get(origin + "/api/image?path=/image/large.png", {signal:AbortSignal.timeout(5000)});
  const [response] = await once(download, "response");
  assert.equal(response.statusCode, 200);
  await delay(100);
  assert.deepEqual(await buffer(response), largeImage);
  assert.equal(response.headers["content-length"], String(largeImage.length));
  assert.equal((await (await request("/api/health")).json()).backend, "ok");
});
