// Keep the experimental sampler's Python dependencies out of the Comfy runtime.
module.exports = {
  requires: { bundle: "ai" },
  run: [{
    when: "{{platform === 'darwin' && arch === 'arm64' && !exists('edit-runtime/mlx-env/bin/python')}}",
    method: "shell.run",
    params: { path: "edit-runtime", message: "uv venv --python 3.12 --allow-existing mlx-env" }
  }, {
    when: "{{platform === 'darwin' && arch === 'arm64'}}",
    method: "shell.run",
    params: {
      path: "edit-runtime", venv: "mlx-env",
      message: [
        "uv pip install --python mlx-env -r ../backend/requirements-mlx.txt",
        "python ../backend/verify_mlx.py"
      ]
    }
  }]
}
