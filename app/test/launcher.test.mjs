import assert from "node:assert/strict";
import {execSync} from "node:child_process";
import os from "node:os";
import {readFileSync} from "node:fs";
import {mock, test} from "node:test";
import launcher from "../../pinokio.js";
import install from "../../install.js";
import start from "../../start.js";

// Evaluates a step's {{...}} template the way Pinokio does, for one machine.
function evaluate(template, {platform, arch, gpu = "apple", release = "25.0.0", ram = 64, files = []}) {
  const scope = {platform, arch, gpu, ram, os: {release: () => release}, exists: path => files.includes(path)};
  return template.replace(/{{(.*?)}}/g, (_, code) => Function(...Object.keys(scope), "return (" + code + ")")(...Object.values(scope)));
}
const runs = (step, machine) => step.when === undefined || evaluate(step.when, machine) === "true";

test("Apple Silicon with macOS 14 or newer installs MLX in place of the BF16 Qwen; other systems install as before", () => {
  const qwen = install.run.find(step => step.params.uri?.includes("qwen3vl_8b_bf16.safetensors"));
  const mlxSteps = install.run.filter(step => step.params.venv === "mlx-env" || step.params.path?.startsWith("edit-runtime/mlx-models")
    || step.params.message?.includes?.("mlx-env"));
  const verify = install.run.filter(step => step.params.message?.includes?.("verify_weights.py"));
  assert.ok(qwen);
  assert.equal(mlxSteps.length, 4);
  assert.equal(mlxSteps.at(-1).params.message, "python ../backend/verify_mlx.py");
  assert.equal(install.run.slice(-4).join(), mlxSteps.join());
  for (const [machine, profile] of [
    [{platform: "darwin", arch: "arm64", release: "23.0.0"}, "mlx"],
    [{platform: "darwin", arch: "arm64", release: "27.2.0"}, "mlx"],
    [{platform: "darwin", arch: "arm64", release: "22.6.0"}, "bf16"],
    [{platform: "darwin", arch: "x64", release: "23.0.0"}, "bf16"],
    [{platform: "linux", arch: "x64"}, "bf16"],
    [{platform: "win32", arch: "x64", gpu: "nvidia"}, "nvidia"],
    [{platform: "linux", arch: "arm64", release: "6.8.0"}, "bf16"],
  ]) {
    const label = JSON.stringify(machine);
    assert.equal(runs(qwen, machine), profile === "bf16", label);
    assert.ok(mlxSteps.every(step => runs(step, machine) === (profile === "mlx")), label);
    for (const step of verify) assert.match(evaluate(step.params.message, machine), new RegExp("verify_weights\\.py " + profile + "( --prepare)?$"), label);
  }
  // The next Install skips the environment and the Qwen download once they exist.
  const {chat} = JSON.parse(readFileSync(new URL("../../backend/mlx_models.json", import.meta.url)));
  const done = {platform: "darwin", arch: "arm64", files: ["edit-runtime/mlx-env/bin/python",
    ...Object.keys(chat.files).map(name => "edit-runtime/mlx-models/" + chat.folder + "/" + name)]};
  assert.ok(!runs(mlxSteps[0], done) && !runs(mlxSteps[2], done));
  assert.ok(runs(mlxSteps[2], {...done, files: done.files.slice(0, -1)}));
});

test("Install stops on unsupported Macs and warns small ones before anything downloads", () => {
  const [stop, noPictures, smallPictures] = install.run;
  assert.ok(install.run[3].params.message.startsWith("git clone"));
  const mac = {platform: "darwin", arch: "arm64", release: "23.0.0"};
  const asked = machine => [stop, noPictures, smallPictures].map(step => runs(step, machine));
  for (const [machine, expected] of [
    [{...mac, arch: "x64", ram: 16}, [true, false, false]],
    [{...mac, release: "22.6.0", ram: 16}, [true, false, false]],
    [{...mac, ram: 16}, [false, true, false]],
    [{...mac, ram: 18}, [false, true, false]],
    [{...mac, ram: 24}, [false, false, true]],
    [{...mac, ram: 32}, [false, false, false]],
    [{...mac, ram: 0}, [false, false, false]],
    [{platform: "win32", arch: "x64", gpu: "nvidia", ram: 16}, [false, false, false]],
    [{platform: "linux", arch: "x64", ram: 16}, [false, false, false]],
    // Update runs Install again. It does not ask once the image model is there.
    [{...mac, ram: 16, files: ["edit-runtime/ComfyUI/models/diffusion_models/ideogram_4.6_bf16.safetensors"]}, [false, false, false]],
  ]) assert.deepEqual(asked(machine), expected, JSON.stringify(machine));
  // Pinokio fails a step when the terminal shows "error:". The command itself must not contain it.
  assert.doesNotMatch(stop.params.message, /error:/i);
  if (process.platform !== "win32") assert.match(execSync(stop.params.message, {encoding: "utf8"}), /^Error: ChatDiffusion needs .*\n$/);
});

test("the menu asks for Install until the runtime this machine uses is ready", async (t) => {
  const release = mock.method(os, "release", () => "23.0.0");
  t.after(() => release.mock.restore());
  for (const [arch, version, missing, expected] of [
    ["arm64", "23.0.0", "qwen3vl_8b_bf16.safetensors", "start.js"],
    ["arm64", "23.0.0", ".chatdiffusion-verified", "install.js"],
    ["arm64", "23.0.0", "model-00002-of-00002.safetensors", "install.js"],
    ["arm64", "22.6.0", "qwen3vl_8b_bf16.safetensors", "install.js"],
    ["arm64", "22.6.0", ".chatdiffusion-verified", "start.js"],
    ["x64", "23.0.0", "qwen3vl_8b_bf16.safetensors", "install.js"],
    ["x64", "23.0.0", ".chatdiffusion-verified", "start.js"],
  ]) {
    release.mock.mockImplementation(() => version);
    // Macs never download the NVIDIA (yebisu) weights.
    const exists = path => !path.endsWith(missing) && !path.includes("yebisu")
    const menu = await launcher.menu({platform: "darwin", arch}, {exists, running: () => false});
    assert.equal(menu.find(item => item.default).href, expected, [arch, version, missing].join(" "));
    assert.ok(!menu.some(item => item.href === "install-mlx.js"));
  }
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
  const downloads = install.run.filter(step => ["fs.download", "hf.download"].includes(step.method)
    && !step.params.path?.startsWith("edit-runtime/mlx-models"));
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
