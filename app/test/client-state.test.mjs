import assert from "node:assert/strict";
import {readFileSync} from "node:fs";
import test from "node:test";
import {runInNewContext, Script} from "node:vm";

const read = file => readFileSync(new URL("../public/" + file, import.meta.url), "utf8");
const state = {};
runInNewContext(read("conversation-state.js"), state);

test("upscale history keeps each method and size independent, including old files", () => {
  const ui = {
    document:{querySelectorAll:()=>[]}, CSS:{escape:id=>id}, dialog:{open:true}, $:()=>({})
  };
  runInNewContext(read("image-actions.js"), ui);
  const sizes = ui.createResolutions();
  const original = {id:"abcdef123456", width:1200, height:1100};
  function copy(id, mode, factor, status) {
    return {id, action:"upscale", init_image:original.id+".png", meta:{parent:original.id},
      upscale_mode:mode, factor, status, image_url:status==="done" ? id+".png" : undefined};
  }
  sizes.update(copy("old", undefined, 2, "done"));
  assert.equal(sizes.current(original), original);
  for (const [mode, factor] of [["natural",2], ["creative",2], ["natural",4]]) {
    const id = mode+factor;
    sizes.update(copy(id, mode, factor, "queued"));
    sizes.update(copy(id, mode, factor, "done"));
    assert.equal(sizes.current(original).id,id);
  }
  sizes.update(copy("oldest",undefined,4,"done"));
  assert.equal(sizes.current(original).id,"natural4");
  assert.equal(ui.upscaleName(copy("old",undefined,2,"done")), "Real-ESRGAN 2×");
  assert.equal(ui.upscaleLimit(original,{factor:4,upscale_mode:"creative"}),"Too large");
  assert.equal(ui.upscaleLimit(original,{factor:4,upscale_mode:"natural"}),"");
});

test("only server actions create buttons and carried proposals show the original text", () => {
  const reply = "Apply changes. Which image did you mean?";
  assert.equal(state.replyButtons({reply}).length, 0);
  assert.equal(state.replyButtons({reply, suggested_actions:[{type:"unknown"}]}).length, 0);
  const [edit] = state.replyButtons({reply, suggested_actions:[{type:"edit", instruction:"Warm the light."}]});
  assert.equal(edit.label, "Apply changes");
  assert.equal(edit.preview, "Warm the light.");
  assert.equal(edit.request.accept_offer, true);
  assert.equal(edit.request.mode, "edit");
  const [generate] = state.replyButtons({reply, suggested_actions:[{type:"generate", instruction:reply}]});
  assert.equal(generate.request.mode, "generate");
  assert.equal(generate.preview, null);
});

test("thumbnail actions bind the file ID independently from the button label", () => {
  const ids = ["c".repeat(12), "b".repeat(12)];
  const buttons = state.replyButtons({suggested_actions:ids.map(image_id => ({type:"select_image", image_id}))});
  assert.equal(buttons[1].label, "Image 2");
  assert.equal(buttons[1].thumbnail, ids[1] + ".png");
  assert.equal(buttons[1].request.choice_id, ids[1]);
  assert.equal(buttons[1].request.mode, "auto");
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
  assert.deepEqual({...target()}, {parentId:"turn", base:null, pending:true});
  items.set("turn", {id:"turn", status:"done", action:"chat", canvas:"upload"});
  assert.deepEqual({...target()}, {parentId:"turn", base:"upload", pending:false});
  items.set("turn", {id:"turn", status:"done", action:"chat", canvas:null, meta:{parent:"image"}});
  assert.equal(target().base, null);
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
  const tree = state.createConversationState(items, item => item.upscaledFrom, drafts);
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

test("successful sends consume only unchanged fields and quick actions preserve the draft", () => {
  const draft = {text:"request", attachments:[{id:"a"}], mode:"generate", layout:null,
    edit_size:"small", lora:"test.safetensors"};
  assert.equal(state.remainingDraft(draft, null), draft);
  const consumed = state.remainingDraft(draft, draft);
  assert.equal(consumed.mode, "auto");
  assert.equal(consumed.attachments.length, 0);
  assert.equal(consumed.text, "");
  assert.equal(consumed.edit_size, "original");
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
