const weights = require("./backend/weights.json")
const modelDir = "edit-runtime/ComfyUI/models"

// Move invalid managed downloads out of the way before Pinokio checks exists().
const verify = (options = "") => ({
  method: "shell.run",
  params: {
    path: "edit-runtime", venv: "env",
    message: "python ../backend/verify_weights.py {{gpu === 'nvidia' ? 'nvidia' : 'bf16'}}" + options
  }
})

const downloads = Object.entries(weights).map(([key, file]) => {
  const hardware = key.startsWith("nvidia_") ? "gpu === 'nvidia' && " :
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

module.exports = {
  requires: { bundle: "ai" },
  run: [{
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
  }, verify(" --prepare"), ...downloads, verify()]
}
