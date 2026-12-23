const os = require("os")
const weights = require("./backend/weights.json")
const mlxModels = require("./backend/mlx_models.json")

module.exports = {
  version: "7.0",
  title: "ChatDiffusion",
  description: "ChatGPT-style image creation, running locally on an open-weight model. Talk to an assistant that reasons about what you want, then makes and edits the pictures. (Powered by Ideogram 4.6 Dev)",
  icon: "icon.png",
  menu: async (kernel, info) => {
    const ready = key => {
      const { folder, name } = weights[key]
      return info.exists("edit-runtime/ComfyUI/models/" + folder + "/" + name)
    }
    const python = kernel.platform === "win32" ? "Scripts/python.exe" : "bin/python"
    // Apple Silicon with macOS 14 or newer runs on MLX with its own 8-bit Qwen, as install.js sets up.
    const mlx = kernel.platform === "darwin" && (kernel.arch || process.arch) === "arm64" &&
      Number(os.release().split(".")[0]) >= 23
    const mlxReady = info.exists("edit-runtime/mlx-env/bin/python") &&
      info.exists("edit-runtime/mlx-env/.chatdiffusion-verified") &&
      Object.values(mlxModels).every(model => Object.keys(model.files).every(name =>
        info.exists("edit-runtime/mlx-models/" + model.folder + "/" + name)))
    const installed = info.exists("edit-runtime/env/pyvenv.cfg") &&
      info.exists("edit-runtime/env/" + python) &&
      info.exists("edit-runtime/ComfyUI/comfy_extras/nodes_ideogram4.py") &&
      ready("vae") && ready("magic_prompt") && ready("swinir_2x") && ready("swinir_4x") &&
      ((ready("nvidia_dit") && ready("nvidia_encoder")) || (ready("bf16_dit") && (mlx ? mlxReady : ready("bf16_encoder"))))
    let running = {
      install: info.running("install.js"),
      start: info.running("start.js"),
      update: info.running("update.js"),
      reset: info.running("reset.js")
    }
    if (running.install) {
      return [{
        default: true,
        icon: "fa-solid fa-plug",
        text: "Installing",
        href: "install.js",
      }]
    } else if (installed || running.start || running.update || running.reset) {
      if (running.start) {
        let local = info.local("start.js")
        if (local && local.url) {
          return [{
            default: true,
            icon: "fa-solid fa-rocket",
            text: "Open Web UI",
            href: local.url,
          }, {
            icon: 'fa-solid fa-terminal',
            text: "Terminal",
            href: "start.js",
          }]
        } else {
          return [{
            default: true,
            icon: 'fa-solid fa-terminal',
            text: "Terminal",
            href: "start.js",
          }]
        }
      } else if (running.update) {
        return [{
          default: true,
          icon: 'fa-solid fa-terminal',
          text: "Updating",
          href: "update.js",
        }]
      } else if (running.reset) {
        return [{
          default: true,
          icon: 'fa-solid fa-terminal',
          text: "Resetting",
          href: "reset.js",
        }]
      } else {
        return [{
          default: true,
          icon: "fa-solid fa-power-off",
          text: "Start",
          href: "start.js",
        }, {
          icon: "fa-solid fa-plug",
          text: "Update",
          href: "update.js",
        }, {
          icon: "fa-solid fa-plug",
          text: "Install",
          href: "install.js",
        }, {
          icon: "fa-regular fa-circle-xmark",
          text: "Reset",
          href: "reset.js",
        }]
      }
    } else {
      return [{
        default: true,
        icon: "fa-solid fa-plug",
        text: "Install",
        href: "install.js",
      }]
    }
  }
}
