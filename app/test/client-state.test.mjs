import assert from "node:assert/strict";
import {readFileSync} from "node:fs";
import test from "node:test";
import {runInNewContext, Script} from "node:vm";

const read = file => readFileSync(new URL("../public/" + file, import.meta.url), "utf8");
const state = {};
runInNewContext(read("conversation-state.js"), state);

test("the Branch option is per action and uses the active chat for inherited images", () => {
  const ui = {openThreadId:"child", gallery:{active:false}, icon:name=>name,
    galleryItems:new Map([["child", {action:"branch"}], ["photo", {image_url:"photo.png"}]]),
    chainOf:()=>[{id:"original"}]};
  runInNewContext(read("image-actions.js"), ui);
  const button = {setAttribute(key, value){this[key]=value}, getAttribute(key){return this[key]}, replaceChildren(){}};
  const option = ui.createBranchOption(button);
  option.reset("photo");
  assert.equal(button.hidden, true);
  option.available = true;
  assert.equal(button.hidden, false);
  assert.equal(option.origin, undefined);
  button.onclick();
  assert.equal(option.origin, "child");
  option.reset("photo");
  assert.equal(option.origin, undefined);
  ui.gallery.active = true;
  option.reset("photo", true);
  assert.equal(option.origin, "original");
  option.reset("unsent-upload");
  assert.equal(button.hidden, true);
  assert.equal(option.origin, undefined);
});

test("retry a branched image job under the existing branch with its original inputs", () => {
  const ui = {structuredClone};
  const saved = runInNewContext(read("image-actions.js") + "\nretryRequests", ui);
  for (const route of ["edit", "expand"]) {
    const payload = {image_id:"source", parent:"source", branch_origin:"chat",
      selection:{x:10, y:4, width:330, height:340}, message:"Add flowers"};
    const item = {id:"job", meta:{parent:"branch"}, seed:71};
    ui.rememberRequest(item, route, payload);
    const {request} = saved.get(item.id);
    assert.equal(request.parent, "branch");
    assert.equal("branch_origin" in request, false);
    assert.equal(payload.branch_origin, "chat");
    assert.deepEqual(request.selection, payload.selection);
    assert.equal(request.message, payload.message);
    if (route === "edit") assert.equal(request.seed, item.seed);
  }
});

test("upscale turns keep their original pixels, chat history and independent download entries", () => {
  const original = {id:"original", created:1, width:1200, height:1100};
  const items = new Map([[original.id,original]]);
  const conversation = state.createConversationState(items, new Map());
  const ui = {conversation, document:{querySelectorAll:()=>[]}, CSS:{escape:id=>id}};
  runInNewContext(read("image-actions.js"), ui);
  const sizes = ui.createResolutions();
  function add(id, mode, factor, parent) {
    const item = {id, action:"upscale", init_image:"original.png", created:items.size+1,
      meta:{parent}, upscale_mode:mode, factor, status:"done", image_url:id+".png"};
    items.set(id,item);
    sizes.update(item);
    return item;
  }
  const legacy = add("old", undefined, 2, "original");
  const natural = add("new", "natural", 2, "old");
  const creative = add("detail", "creative", 2, "new");
  const large = add("large", "natural", 4, "detail");
  const chain = conversation.chainOf("original");
  assert.equal(conversation.buildChains().length, 1);
  assert.deepEqual(Array.from(conversation.threadBranch(chain).path, item => item.id),
    ["original","old","new","detail","large"]);
  assert.equal(conversation.continuation("original","detail"), "detail");
  assert.equal(conversation.continuation("original",null), "large");
  for (const file of [legacy, natural, creative, large]) {
    assert.equal(sizes.lookup("original/original",file),file);
  }
  items.set("branch",{id:"branch",action:"branch",meta:{parent:"original"},created:6});
  const branched = add("inherited", "natural", 2, "branch");
  assert.equal(sizes.lookup("branch/original",natural),branched);
  assert.equal(sizes.lookup("original/original",natural),natural);
  assert.equal(ui.upscaleName(legacy), "Real-ESRGAN 2×");
  assert.equal(ui.upscaleLimit(original,{factor:4,upscale_mode:"creative"}),"Too large");
  assert.equal(ui.upscaleLimit(original,{factor:4,upscale_mode:"natural"}),"");
});

test("the single Upscale button only opens choices and queues the chosen method and size", async () => {
  const item = {id:"original", width:672, height:384, image_url:"original.png"};
  const requests = [];
  const el = tag => ({
    tag, dataset:{}, childNodes:[], closest:() => null, replaceWith() {},
    append(...nodes) { this.childNodes.push(...nodes); },
    replaceChildren() { this.childNodes = []; },
    setAttribute(key, value) { this[key] = value; },
    addEventListener(type, handler) { this[type] = handler; }
  });
  const ui = {
    el, icon:el, document:{querySelectorAll:()=>[]}, CSS:{escape:id=>id}, requestAnimationFrame() {},
    conversation:{continuation:()=>"tip"}, navigation:0, editTarget:null, latestId:"tip", draftKey:null,
    gallery:{active:false}, dialog:{open:false}, openJob() {},
    enqueue(route, payload) { requests.push({route, ...payload}); return {id:"job"}; }
  };
  runInNewContext(read("image-actions.js"), ui);
  const row = el("div");
  ui.createResolutions().mount(item, row, "chat");
  const buttons = node => node.childNodes.filter(child => child.tag === "button");
  const triggers = buttons(row.childNodes[0]);
  assert.equal(triggers.length, 1);
  const [trigger] = triggers;
  assert.equal(trigger.onclick, undefined);
  const menu = trigger.popoverTargetElement;
  menu.beforetoggle({newState:"open"});
  const options = buttons(menu);
  assert.equal(options.length, 4);
  assert.deepEqual(requests, []);
  await options.find(option => option["aria-label"].startsWith("Creative · Upscale 4×")).onclick();
  assert.deepEqual(requests, [{route:"upscale", image_id:"original", parent:"tip", upscale_mode:"creative", factor:4}]);
});

test("selected results show their own preview through a failed load and retry, history stays lazy", () => {
  class Image {
    style = {};
    remove() { this.parentNode = null; }
  }
  const ui = {
    Image, el:() => ({}), thumbnailUrl:item => item.image_url + "&thumbnail=1",
    canvasButton:image => ({image, append(preview) { this.preview = preview; preview.parentNode = this; }})
  };
  runInNewContext(read("image-actions.js"), ui);
  const item = {id:"second", image_url:"/api/image?path=second.png", width:2688, height:1536};
  const {frame, retry} = ui.resultImage(item, "Edit", "parent", true);
  assert.equal(frame.image.loading, "eager");
  assert.equal(frame.image.fetchPriority, "high");
  assert.equal(frame.preview.src, item.image_url + "&thumbnail=1");
  frame.image.onerror();
  assert.equal(frame.hidden, false);
  assert.equal(retry.hidden, false);
  assert.equal(frame.preview.parentNode, frame);
  retry.onclick();
  assert.equal(frame.image.src, item.image_url);
  assert.equal(retry.hidden, true);
  frame.image.onload();
  assert.equal(frame.preview.parentNode, null);

  const missing = ui.resultImage(item, "Edit", "parent", true);
  missing.frame.image.onerror();
  missing.frame.preview.onerror();
  assert.equal(missing.frame.hidden, true);
  assert.equal(missing.retry.hidden, false);
  const older = ui.resultImage(item, "Edit", "parent", false);
  assert.equal(older.frame.image.loading, "lazy");
  assert.equal(older.frame.preview, undefined);
});

test("image viewer closes on empty margins but ignores pixels, controls and drags", () => {
  const handlers = {};
  const dialog = {
    addEventListener(type, handler) { handlers[type] = handler; },
    querySelector: () => null
  };
  const image = {
    naturalWidth:400, naturalHeight:800, addEventListener() {},
    getBoundingClientRect: () => ({left:20, top:60, width:800, height:600})
  };
  const viewport = {addEventListener() {}};
  const elements = {editorViewport:viewport, editorImage:image, editorFiles:{}};
  let closed = 0;
  const ui = {$:id => elements[id], ResizeObserver:class { observe() {} }, closeEditor:() => closed++};
  runInNewContext(read("image-actions.js"), ui);
  ui.createImageViewer(dialog);
  const point = (target, clientX, clientY) => ({target, clientX, clientY, isPrimary:true, button:0});
  function clicksOutside(down, up = down) {
    const before = closed;
    handlers.pointerdown(down);
    handlers.click(up);
    return closed > before;
  }
  const margin = point(image, 120, 360);
  const center = point(image, 420, 360);
  assert.equal(clicksOutside(margin), true);
  assert.equal(clicksOutside(center), false);
  assert.equal(clicksOutside(point(image, 271, 360), point(image, 269, 360)), false);
  assert.equal(clicksOutside(margin, point(image, 150, 360)), false);
  assert.equal(clicksOutside(center, point(viewport, 420, 360)), false);
  assert.equal(clicksOutside(point(elements.editorFiles, 30, 10)), false);
  assert.equal(clicksOutside(point(dialog, 8, 100)), true);
  assert.equal(clicksOutside(point(viewport, 50, 300)), true);
  image.naturalWidth = 1600;
  assert.equal(clicksOutside(point(image, 420, 90)), true);
  assert.equal(clicksOutside(margin), false);
});

test("sidebar follows the running upscale, queued work and then the last unread result", () => {
  const ready = new Set();
  const first = {id:"first",action:"upscale",status:"running"};
  const next = {id:"second",action:"upscale",status:"queued"};
  const chain = [first, next];
  assert.deepEqual({...state.chainActivity(chain,ready)}, {job:first, waiting:1});
  first.status = "done";
  ready.add(first.id);
  assert.equal(state.chainActivity(chain,ready).job, next);
  next.status = "done";
  ready.add(next.id);
  assert.equal(state.chainActivity(chain,ready).job, next);
  ready.clear();
  assert.deepEqual({...state.chainActivity(chain,ready)}, {job:undefined,waiting:0});
});

test("the local page and all of its classic scripts parse in one scope", () => {
  const page = read("index.html");
  const scripts = [...page.matchAll(/<script(?: src="\/([^"]+)")?>([\s\S]*?)<\/script>/g)];
  assert.ok(scripts.length);
  new Script(scripts.map(([, path, source]) => path ? read(path) : source).join("\n"));
});

test("Thinking requires confirmation and never overrides a selection after closing the dialog", async () => {
  const elements = {};
  const byId = id => elements[id] ??= {showModal() {this.open = true;}, close() {this.open = false; this.onclose();}};
  const requests = [];
  const context = {
    document: {getElementById: byId}, clearTimeout, setTimeout, confirm: () => true,
    async fetch(url, options) {
      const command = options.body && JSON.parse(options.body).action;
      requests.push(command || "status");
      const state = command === "download" ? "ready" : "missing";
      return {ok:true, json: async () => ({state, received:state === "ready" ? 10 : 0, total:10})};
    }
  };
  const controls = runInNewContext(read("effort.js") + "\neffortControls", context);
  controls.configure({efforts:["auto", "fast", "thinking"], mlx:false});
  assert.equal(controls.settings().effort, "auto");
  function select(value) {
    elements.effort.value = value;
    elements.effort.onchange();
  }
  select("fast");
  assert.equal(requests.length, 0);
  select("thinking");
  assert.equal(controls.settings().effort, "fast");
  elements.modelClose.onclick();
  await new Promise(setImmediate);
  assert.equal(controls.settings().effort, "fast");
  assert.deepEqual(requests, ["status"]);
  select("thinking");
  await new Promise(setImmediate);
  elements.modelAction.onclick();
  await new Promise(setImmediate);
  assert.equal(controls.settings().effort, "thinking");
  assert.equal(elements.modelDialog.open, false);
  elements.manageModel.onclick();
  await new Promise(setImmediate);
  assert.equal(controls.settings().effort, "auto");
  assert.deepEqual(requests, ["status", "status", "download", "status"]);
});

test("queued followups wait for the actual canvas, even after an intervening reply or failure", () => {
  const items = new Map([
    ["image", {id:"image", status:"done", canvas:"image"}],
    ["turn", {id:"turn", status:"running", meta:{parent:"image"}, canvas_pending:true}],
    ["failed", {id:"failed", status:"error", meta:{parent:"turn"}}]
  ]);
  const target = () => state.conversationTarget(items, "failed");
  assert.deepEqual({...target()}, {parentId:"turn", base:null, pending:true, pointed:false});
  items.set("turn", {id:"turn", status:"done", action:"chat", canvas:"upload"});
  assert.deepEqual({...target()}, {parentId:"turn", base:"upload", pending:false, pointed:false});
  items.set("turn", {id:"turn", status:"done", action:"chat", canvas:null, meta:{parent:"image"}});
  assert.equal(target().base, null);
});

test("only a branch made on a picture ties the next message to that picture", () => {
  const items = new Map([
    ["image", {id:"image", status:"done", canvas:"image", image_url:"/image/image.png"}],
    ["reply", {id:"reply", status:"done", action:"chat", canvas:"image", meta:{parent:"image"}}],
    ["onImage", {id:"onImage", status:"done", action:"branch", canvas:"image", meta:{source:"image", side:"assistant", parent:"image"}}],
    ["onReply", {id:"onReply", status:"done", action:"branch", canvas:"image", meta:{source:"reply", side:"assistant", parent:"reply"}}],
    ["revise", {id:"revise", status:"done", action:"branch", canvas:null, meta:{source:"image", side:"user", parent:null}}],
    ["next", {id:"next", status:"done", action:"chat", canvas:"image", meta:{parent:"onImage"}}]
  ]);
  const pointed = id => state.conversationTarget(items, id).pointed;
  assert.equal(pointed("onImage"), true);
  assert.equal(state.conversationTarget(items, "onImage").base, "image");
  for (const id of ["image", "reply", "onReply", "revise", "next", "missing"]) assert.equal(pointed(id), false, id);
});

test("only followups with new images wait for numbering, and a resolved canvas counts toward the limit", () => {
  const pending = {pending:true, base:null};
  assert.equal(state.referencePlan(pending, 0, 2).notice, "");
  assert.equal(state.referencePlan(pending, 1, 2).firstNumber, null);
  assert.ok(state.referencePlan(pending, 1, 2).notice);
  assert.deepEqual({...state.referencePlan({base:"photo"}, 1, 2)}, {firstNumber:2, notice:""});
  assert.deepEqual({...state.referencePlan({base:null}, 2, 2)}, {firstNumber:1, notice:""});
  assert.ok(state.referencePlan({base:"photo"}, 2, 2).notice);
});

test("background rendering keeps the exact draft parent until the user navigates", () => {
  const items = new Map([["start", {id:"start", created:1}]]);
  const drafts = new Map();
  const tree = state.createConversationState(items, drafts);
  tree.select("start", [items.get("start")]);
  items.set("next", {id:"next", created:2, meta:{parent:"start"}});
  const chain = tree.chainOf("start");
  assert.equal(tree.threadBranch(chain, "start", true).path.at(-1).id, "start");
  assert.equal(tree.threadBranch(chain).path.at(-1).id, "next");
  drafts.set("start", {text:"unsubmitted"});
  assert.equal(tree.threadBranch(chain).path.at(-1).id, "start");
  items.set("branch", {id:"branch", created:3, action:"branch", meta:{parent:"start"}});
  assert.equal(tree.chainOf("branch").length, 1);
  assert.deepEqual(Array.from(tree.inheritedTurns(items.get("branch")), item => item.id), ["start"]);
});

test("seed entry is optional for generation and exact for an individual variation", () => {
  assert.equal(state.parseSeed(" "), undefined);
  assert.equal(state.parseSeed("0"), 0);
  assert.equal(state.parseSeed(" 234623407362418 "), 234623407362418);
  assert.equal(state.parseSeed(String(Number.MAX_SAFE_INTEGER)), Number.MAX_SAFE_INTEGER);
  assert.throws(() => state.parseSeed("", true), /seed/);
  for (const input of ["1.3", "-3", "1e3", "9,000", "abc", "9007199254740992"]) {
    assert.throws(() => state.parseSeed(input), /seed/);
  }
});

test("an edit keeps the picture's size up to the composer's largest canvas", () => {
  assert.equal(state.editFit(1344, 768), null);
  assert.equal(state.editFit(1536, 1536), null);
  // The server's canvas_size gives the same sizes (backend/test_image_actions.py).
  assert.deepEqual([...state.editFit(5376, 3072)], [2032, 1161]);
  assert.deepEqual([...state.editFit(4032, 3024)], [1774, 1330]);
  assert.deepEqual([...state.editFit(6000, 4000)], [1881, 1254]);
});

test("successful sends consume only unchanged fields and quick actions preserve the draft", () => {
  const draft = {text:"request", attachments:[{id:"a"}], mode:"generate", layout:null,
    edit_size:"small", lora:"test.safetensors", seed:"0"};
  assert.equal(state.remainingDraft(draft, null), draft);
  const consumed = state.remainingDraft(draft, draft);
  assert.equal(consumed.mode, "auto");
  assert.equal(consumed.attachments.length, 0);
  assert.equal(consumed.text, "");
  assert.equal(consumed.edit_size, "auto");
  assert.equal(consumed.seed, undefined);
  assert.equal(state.remainingDraft({...draft, seed:"41"}, draft).seed, "41");
  const updated = {...draft, text:"next", attachments:[{id:"b"}], mode:"edit", layout:{}};
  assert.deepEqual({...state.remainingDraft(updated, draft)}, updated);
  const changedAdapter = state.remainingDraft({...draft, lora:"another.safetensors"}, draft);
  assert.equal(changedAdapter.lora, "another.safetensors");
});

// Fake the browser's transport and scheduler. These tests make no network
// requests and never read the local image library.
function queueFor(responses) {
  const paths = [], connected = [], delays = [];
  const context = {
    fetch: async path => {
      paths.push(path);
      const body = await responses.shift();
      return {ok:!!body, json:async () => body};
    },
    clearTimeout() {},
    setTimeout(fn, ms) { delays.push(ms); }
  };
  runInNewContext(read("job-queue.js"), context);
  const items = new Map();
  const queue = context.createJobQueue({
    items, imageUrl:id => "/images/" + id,
    onChanges() {}, onReady() {}, rememberRequest() {},
    onConnection:ok => connected.push(ok)
  });
  return {...queue, paths, connected, delays, items};
}
const snapshot = (cursor, items, instance = "a") => ({cursor, items, instance});

test("a missing result keeps its turn through a stale completion and can be restored", async () => {
  const done = {id:"b", status:"done", action:"edit", image:"/image/b.png", canvas:"b", meta:{parent:"a"}};
  const missing = {...done, image:null, image_missing:true, canvas:null};
  const q = queueFor([snapshot(1,[done]), {items:[missing]},
    {...snapshot(2,[]), history_required:true}, {items:[done]}]);
  await q.poll();
  const turn = q.items.get("b");
  assert.equal(turn.meta.parent, "a");
  assert.equal(turn.image_url, undefined);
  assert.equal(turn.canvas, null);
  await q.poll();
  assert.equal(q.items.get("b").image_url, "/images/b");
  assert.ok(!q.items.get("b").image_missing);
});

test("poll cadence is fast before the first token, slower for renders and idle libraries", async () => {
  const q = queueFor([
    snapshot(1, [{id:"a", action:"pending", status:"queued"}]), {items:[]},
    snapshot(2, [{id:"a", action:"pending", phase:"routing", status:"running"}]),
    snapshot(3, [{id:"a", action:"generate", status:"running"}]),
    snapshot(4, [{id:"a", image:"/image/a.png", status:"done"}]),
    null, snapshot(4, [])
  ]);
  for (let i = 0; i < 6; i++) await q.poll();
  assert.deepEqual(q.delays, [160, 160, 800, 4500, 1500, 4500]);
  assert.deepEqual(q.connected, [true, true, true, true, false, true]);
  assert.equal(q.items.get("a").image_url, "/images/a");
  assert.equal(q.paths.at(-1), "/api/jobs?after=4");
});

test("a restart recovers completed jobs and replays the new cursor without losing unfinished turns", async () => {
  const q = queueFor([
    snapshot(9, ["missed", "lost"].map(id => ({id, status:"running", canvas_pending:true}))),
    {items:[]}, snapshot(1, [], "b"), snapshot(1, [{id:"fresh", status:"queued"}], "b"),
    {items:[{id:"missed", action:"chat", reply:"saved", canvas:"upload"}]}
  ]);
  await q.poll();
  await q.poll();
  assert.deepEqual(q.paths.slice(-3), ["/api/jobs?after=9", "/api/jobs?after=0", "/api/history"]);
  assert.equal(q.items.get("missed").status, "done");
  assert.equal(q.items.get("missed").canvas_pending, false);
  assert.equal(q.items.get("lost").status, "error");
  assert.equal(q.items.get("fresh").status, "queued");
});

test("a sleeping tab catches up after its completion cursor expires", async () => {
  const running = id => ({id, status:"running", canvas_pending:true});
  const q = queueFor([
    snapshot(2, ["saved", "lost", "active"].map(running)), {items:[]},
    {...snapshot(500, [running("active")]), history_required:true},
    {items:[{id:"saved", action:"chat", reply:"Done", canvas:"photo"}]},
    snapshot(501, [])
  ]);
  await q.poll();
  await q.poll();
  assert.equal(q.items.get("saved").status, "done");
  assert.equal(q.items.get("lost").status, "error");
  assert.equal(q.items.get("active").status, "running");
  await q.poll();
  assert.deepEqual(q.paths.slice(-3), ["/api/jobs?after=2", "/api/history", "/api/jobs?after=500"]);
});

test("late submission and queue responses cannot roll back a completed history entry", async () => {
  const queued = {id:"a", status:"queued", action:"pending", canvas_pending:true};
  const q = queueFor([snapshot(1, [queued]), {items:[{id:"a", action:"chat", reply:"ready", canvas:"b"}]},
    {item:queued}, snapshot(2, [])]);
  await q.poll();
  const result = await q.enqueue("chat", {message:"hello"});
  assert.equal(result.status, "done");
  assert.equal(result.reply, "ready");
  assert.equal(result.canvas, "b");
});
