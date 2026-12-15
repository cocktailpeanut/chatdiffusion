import assert from "node:assert/strict";
import {test} from "node:test";
import launcher from "../../pinokio.js";
import install from "../../install.js";
import start from "../../start.js";
import mlx from "../../install-mlx.js";

test("the MLX installer is optional and isolated on Apple Silicon", async () => {
  for (const [platform, arch] of [["darwin", "arm64"], ["darwin", "x64"], ["win32", "arm64"]]) {
    const menu = await launcher.menu({platform, arch}, {exists: () => true, running: () => false});
    assert.equal(menu.some(item => item.href === "install-mlx.js"), platform === "darwin" && arch === "arm64");
    assert.equal(menu.find(item => item.default).href, "start.js");
  }
  assert.equal((await defaultItem({active: "install-mlx.js"})).href, "install-mlx.js");
  assert.equal(mlx.run.at(-1).params.venv, "mlx-env");
  assert.ok(mlx.run.every(step => step.when.includes("darwin") && step.when.includes("arm64")));
});

async function defaultItem({platform = "win32", missing = "", active, url} = {}) {
  const menu = await launcher.menu({platform}, {
    exists: path => !missing || !path.endsWith(missing),
    running: path => path === active,
    local: () => ({url})
  });
  const selected = menu.filter(item => item.default);
  assert.equal(selected.length, 1);
  return selected[0];
}

test("incomplete runtime offers installation and respects platform interpreter paths", async () => {
  for (const missing of ["Scripts/python.exe", "pyvenv.cfg", "nodes_ideogram4.py", ".pth", ".safetensors"]) {
    assert.equal((await defaultItem({missing})).text, "Install");
  }
  assert.equal((await defaultItem({platform: "darwin", missing: "bin/python"})).text, "Install");
  assert.equal((await defaultItem({platform: "linux", missing: "Scripts/python.exe"})).text, "Start");
  assert.equal((await defaultItem()).text, "Start");
});

test("running scripts retain the default menu while files change", async () => {
  for (const active of ["install.js", "reset.js", "update.js", "start.js"]) {
    assert.equal((await defaultItem({active, missing: "pyvenv.cfg"})).href, active);
  }
  const url = "http://127.0.0.1:8107";
  assert.equal((await defaultItem({active: "start.js", url})).href, url);
  assert.equal(start.daemon, true);
  for (const [i, key] of [[0, "backend_url"], [2, "url"]]) {
    const [on] = start.run[i].params.on;
    assert.equal(new RegExp(on.event.slice(1, -1)).exec("Running at " + url)[1], url);
    assert.equal(on.done, true);
    assert.equal(start.run[i+1].method, "local.set");
    assert.equal(start.run[i+1].params[key], "{{input.event[1]}}");
  }
});

test("installation checks each end of the model download sequence without deleting legacy files", () => {
  assert.equal(install.requires.bundle, "ai");
  const downloads = install.run.filter(step => ["fs.download", "hf.download"].includes(step.method));
  assert.ok(downloads.length);
  const before = install.run[install.run.indexOf(downloads[0]) - 1];
  const after = install.run[install.run.indexOf(downloads.at(-1)) + 1];
  for (const step of [before, after]) {
    assert.equal(step.method, "shell.run");
    assert.equal(step.params.venv, "env");
    assert.equal(step.params.path, "edit-runtime");
    assert.match(step.params.message, /verify_weights\.py/);
  }
  assert.equal(before.params.message, after.params.message + " --prepare");
  assert.ok(!install.run.some(step => step.method === "fs.rm"));
});

test("both native SwinIR scales are installed and required, legacy weights are optional", async () => {
  const downloads = install.run.filter(s => s.method === "fs.download" && s.params.dir.endsWith("/upscale_models"));
  assert.equal(downloads.length, 2);
  for (const scale of [2,4]) {
    const name = "SwinIR-S_x" + scale + ".pth";
    assert.ok(downloads.some(s => s.params.uri.endsWith(name)));
    assert.equal((await defaultItem({missing:name})).href, "install.js");
  }
  assert.equal((await defaultItem({missing:"realesr-general-x4v3.pth"})).href, "start.js");
});
