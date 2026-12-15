const weights = require("./backend/weights.json")

module.exports = {
  version: "7.0",
  title: "ChatDiffusion",
  description: "Chat, create images and edit them locally with Qwen3-VL and Ideogram 4.6 Dev.",
  icon: "icon.png",
  menu: async (kernel, info) => {
    const ready = key => {
      const { folder, name } = weights[key]
      return info.exists("edit-runtime/ComfyUI/models/" + folder + "/" + name)
    }
    const python = kernel.platform === "win32" ? "Scripts/python.exe" : "bin/python"
    const installed = info.exists("edit-runtime/env/pyvenv.cfg") &&
      info.exists("edit-runtime/env/" + python) &&
      info.exists("edit-runtime/ComfyUI/comfy_extras/nodes_ideogram4.py") &&
      ready("vae") && ready("magic_prompt") && ready("swinir_2x") && ready("swinir_4x") &&
      ((ready("nvidia_dit") && ready("nvidia_encoder")) || (ready("bf16_dit") && ready("bf16_encoder")))
    let running = {
      install: info.running("install.js"),
      mlx: info.running("install-mlx.js"),
      start: info.running("start.js"),
      update: info.running("update.js"),
      reset: info.running("reset.js")
    }
    if (running.install || running.mlx) {
      return [{
        default: true,
        icon: "fa-solid fa-plug",
        text: running.mlx ? "Installing MLX" : "Installing",
        href: running.mlx ? "install-mlx.js" : "install.js",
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
        const menu = [{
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
        if (kernel.platform === "darwin" && (kernel.arch || process.arch) === "arm64" && ready("bf16_dit")) {
          menu.push({
            icon: "fa-solid fa-microchip",
            text: "Install MLX (experimental)",
            href: "install-mlx.js",
          })
        }
        return menu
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
