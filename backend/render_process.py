"""One queue-owned inference subprocess. Keep Qwen warm between text turns."""

import json
import os
import subprocess
from pathlib import Path


PROJECT = Path(__file__).resolve().parent.parent
RUNTIME = PROJECT / "edit-runtime"
CORE = RUNTIME / "ComfyUI"
PYTHON = RUNTIME / "env" / ("Scripts/python.exe" if os.name == "nt" else "bin/python")


class InferenceSession:
    def __init__(self):
        self.proc = None

    def close(self):
        proc, self.proc = self.proc, None
        if proc is None:
            return
        with proc:
            try:
                proc.stdin.close()
                proc.wait(timeout=5)
            except (OSError, subprocess.TimeoutExpired):
                proc.kill()

    def request(self, request, *, on_phase, on_progress=None, on_text=None):
        if self.proc is None or self.proc.poll() is not None:
            self.close()
            env = {**os.environ, "PYTHONIOENCODING": "utf-8", "TQDM_DISABLE": "1",
                   "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"}
            self.proc = subprocess.Popen(
                [str(PYTHON), "-X", "faulthandler", "-u", str(Path(__file__).with_name("engine46.py"))],
                stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                text=True, encoding="utf-8", errors="replace", env=env)
        proc = self.proc
        try:
            proc.stdin.write(json.dumps(request) + "\n")
            proc.stdin.flush()
            last_line = ""
            phase = "starting"
            for line in proc.stdout:
                if line.startswith("RENDER_PROGRESS "):
                    step, total = map(int, line.split()[1:])
                    on_progress(step, total)
                elif line.startswith("RENDER_PHASE "):
                    phase = line.split()[1]
                    on_phase(phase)
                elif line.startswith("CHAT_TEXT "):
                    on_text(json.loads(line.removeprefix("CHAT_TEXT ")))
                elif line.startswith("INFERENCE_RESULT "):
                    return json.loads(line.removeprefix("INFERENCE_RESULT "))
                elif line.strip():
                    last_line = line.strip()
                    print(last_line, flush=True)
            code = proc.wait()
            detail = last_line or f"worker exit code {code}"
            if os.name == "nt" and code & 0x80000000:
                detail = f"Windows exception 0x{code & 0xffffffff:08X}"
            raise RuntimeError(f"Inference failed during {phase}: {detail}")
        except Exception:
            self.close()
            raise
        finally:
            # Return the entire GPU allocation after diffusion, including on
            # native failures. The chat encoder is handed to the renderer once.
            if request.get("operation") != "talk":
                self.close()
