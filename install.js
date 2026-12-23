const weights = require("./backend/weights.json")
const mlxModels = require("./backend/mlx_models.json")
const modelDir = "edit-runtime/ComfyUI/models"
// Apple Silicon with macOS 14 or newer (Darwin 23), where the pinned MLX is published, runs chat and
// rendering on MLX. It reads ComfyUI's BF16 image model with an 8-bit MLX Qwen instead of the BF16 Qwen.
// ComfyUI stays installed there for its model files and natural upscaling. Keep in step with mlx_runtime.py.
const mlx = "(platform === 'darwin' && arch === 'arm64' && Number(os.release().split('.')[0]) >= 23)"

// Move invalid managed downloads out of the way before Pinokio checks exists().
const verify = (options = "") => ({
  method: "shell.run",
  params: {
    path: "edit-runtime", venv: "env",
    message: "python ../backend/verify_weights.py {{gpu === 'nvidia' ? 'nvidia' : " + mlx + " ? 'mlx' : 'bf16'}}" + options
  }
})

const downloads = Object.entries(weights).map(([key, file]) => {
  const hardware = key.startsWith("nvidia_") ? "gpu === 'nvidia' && " :
    key === "bf16_encoder" ? "gpu !== 'nvidia' && !" + mlx + " && " :
    key.startsWith("bf16_") ? "gpu !== 'nvidia' && " : ""
  const when = "{{" + hardware + "!exists('" + modelDir + "/" + file.folder + "/" + file.name + "')}}"
  if (file.gated) {
    return {
      when,
      method: "hf.download",
      params: { _: [file.repo, file.remote], revision: file.revision, "local-dir": modelDir }
    }
  }
  return {
    when,
    method: "fs.download",
    params: {
      uri: file.uri || "https://huggingface.co/" + file.repo + "/resolve/" + file.revision + "/" + file.remote + "?download=true",
      dir: modelDir + "/" + file.folder
    }
  }
})

// MLX, mflux and mlx-vlm in their own environment, and the pinned 8-bit MLX Qwen.
const mlxRuntime = [{
  when: "{{" + mlx + " && !exists('edit-runtime/mlx-env/bin/python')}}",
  method: "shell.run",
  params: { path: "edit-runtime", message: "uv venv --python 3.12 --allow-existing mlx-env" }
}, {
  when: "{{" + mlx + "}}",
  method: "shell.run",
  params: { path: "edit-runtime", venv: "mlx-env", message: "uv pip install --python mlx-env -r ../backend/requirements-mlx.txt" }
}, ...Object.values(mlxModels).map(model => ({
  when: "{{" + mlx + " && !(" + Object.keys(model.files).map(name =>
    "exists('edit-runtime/mlx-models/" + model.folder + "/" + name + "')").join(" && ") + ")}}",
  method: "hf.download",
  params: { path: "edit-runtime/mlx-models", _: [model.repo], revision: model.revision, "local-dir": model.folder }
})), {
  // Checks the pinned files and samples a tiny model, then enables the runtime.
  when: "{{" + mlx + "}}",
  method: "shell.run",
  params: { path: "edit-runtime", venv: "mlx-env", message: "python ../backend/verify_mlx.py" }
}]

// Checked before anything downloads. The pinned PyTorch has no build for Intel Macs or macOS 13.
const unsupportedMac = {
  when: "{{platform === 'darwin' && !" + mlx + "}}",
  method: "shell.run",
  // Pinokio stops the script at a printed error line. The command holds it in two pieces so only the output matches.
  params: { message: "printf 'Error%s\\n' ': ChatDiffusion needs an Apple Silicon Mac with macOS 14 or newer. Nothing was downloaded.'" }
}

// The Mac worker plans for half of the memory (mac_engine.py), so a smaller Mac refuses pictures it cannot fit.
// Asked only before the first download of the image model. Closing the dialog installs nothing.
const memoryWarning = (condition, title, description) => ({
  when: "{{" + mlx + " && " + condition + " && !exists('" + modelDir + "/" + weights.bf16_dit.folder + "/" + weights.bf16_dit.name + "')}}",
  method: "input",
  params: { title, description, confirm: "Install anyway" }
})
const memoryWarnings = [
  memoryWarning("ram > 0 && ram < 24", "This Mac cannot make pictures with ChatDiffusion",
    "Making pictures needs a Mac with at least 24 GB of memory, and 32 GB for full-size ones. " +
    "The download is about 30 GB. To cancel, close this dialog and stop the script."),
  memoryWarning("ram >= 24 && ram < 32", "This Mac can only make small pictures",
    "With 24 GB of memory, ChatDiffusion makes new pictures up to about 864 x 864 and refuses larger ones. " +
    "Full-size pictures need 32 GB. The download is about 30 GB. To cancel, close this dialog and stop the script.")
]

module.exports = {
  requires: { bundle: "ai" },
  run: [unsupportedMac, ...memoryWarnings, {
    when: "{{!exists('edit-runtime/ComfyUI/.git')}}",
    method: "shell.run",
    params: { message: "git clone --depth 1 --branch v0.48.0 https://github.com/Comfy-Org/ComfyUI.git edit-runtime/ComfyUI" }
  }, {
    when: "{{!exists('edit-runtime/env/pyvenv.cfg') || !exists(platform === 'win32' ? 'edit-runtime/env/Scripts/python.exe' : 'edit-runtime/env/bin/python')}}",
    method: "shell.run",
    params: { path: "edit-runtime", message: "uv venv --python 3.12 --allow-existing env" }
  }, {
    when: "{{gpu === 'nvidia'}}",
    method: "shell.run",
    params: {
      path: "edit-runtime", venv: "env",
      message: "uv pip install --python env torch==2.12.1 torchvision==0.27.1 --index-url https://download.pytorch.org/whl/cu132"
    }
  }, {
    when: "{{gpu !== 'nvidia'}}",
    method: "shell.run",
    params: {
      path: "edit-runtime", venv: "env",
      message: "uv pip install --python env torch==2.12.1 torchvision==0.27.1 --torch-backend=auto"
    }
  }, {
    method: "shell.run",
    params: {
      path: "edit-runtime", venv: "env",
      message: "uv pip install --python env -r ComfyUI/requirements.txt transformers==5.27.0"
    }
  }, verify(" --prepare"), ...downloads, verify(), ...mlxRuntime]
}
