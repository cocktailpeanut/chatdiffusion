const weights = require("./backend/weights.json")
const modelDir = "edit-runtime/ComfyUI/models"

// Retire only the files downloaded by the previous installer. Existing
// ComfyUI checkouts can also contain the user's own nodes and weights.
const retiredWeights = [
  "comfy/models/diffusion_models/ideogram4_fp8_scaled.safetensors",
  "comfy/models/diffusion_models/ideogram4_unconditional_fp8_scaled.safetensors",
  "comfy/models/text_encoders/qwen3vl_8b_fp8_scaled.safetensors",
  "app/models/Qwen3-4B-Instruct-2507-Q4_K_M.gguf",
  "app/models/Qwen3VL-8B-Instruct-Q4_K_M.gguf",
  "app/models/mmproj-Qwen3VL-8B-Instruct-Q8_0.gguf"
]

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
    when: "{{!exists('edit-runtime/env/pyvenv.cfg')}}",
    method: "shell.run",
    params: { path: "edit-runtime", message: "uv venv --python 3.12 env" }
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
  }, ...downloads, ...retiredWeights.map(path => ({
    when: "{{exists('" + path + "')}}",
    method: "fs.rm",
    params: { path }
  }))]
}
