"""One queue-owned inference subprocess. Keep Qwen warm between text turns."""

import json
import os
import subprocess
import sys
import threading
import time
from contextlib import contextmanager, suppress
from pathlib import Path

from job_errors import InferenceError


PROJECT = Path(__file__).resolve().parent.parent
RUNTIME = PROJECT / "edit-runtime"
CORE = RUNTIME / "ComfyUI"
PYTHON = RUNTIME / "env" / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
WORKER = Path(__file__).with_name("engine46.py")


def _timeout():
    default = 900
    try:
        value = float(os.environ.get("CHATDIFFUSION_WORKER_TIMEOUT", default))
    except ValueError:
        return default
    return value if 0 < value <= threading.TIMEOUT_MAX else default


@contextmanager
def _watchdog(proc, seconds):
    """Interrupt stalled pipe writes as well as reads, on Windows and Unix."""
    done = threading.Event()
    deadline = time.monotonic() + seconds
    expired = False

    def heartbeat():
        nonlocal deadline
        deadline = time.monotonic() + seconds

    def monitor():
        nonlocal expired
        while not done.wait(max(0, deadline - time.monotonic())):
            if time.monotonic() >= deadline:
                expired = True
                proc.kill()
                return

    timer = threading.Thread(target=monitor, daemon=True)
    timer.start()
    try:
        yield heartbeat
    finally:
        done.set()
        timer.join()
        if expired:
            raise InferenceError("worker_timeout", f"No inference progress for {seconds:g} seconds. "
                                 "The stalled worker was stopped. You can retry.") from None


class InferenceSession:
    def __init__(self, timeout=None):
        self.proc = None
        self.timeout = _timeout() if timeout is None else timeout

    def close(self):
        proc, self.proc = self.proc, None
        if proc is None:
            return
        with proc.stdout:
            with suppress(OSError):
                proc.stdin.close()  # The worker may already have exited.
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()

    def request(self, request, *, on_phase, on_progress=None, on_text=None):
        if self.proc is None or self.proc.poll() is not None:
            self.close()
            env = {**os.environ, "PYTHONIOENCODING": "utf-8", "TQDM_DISABLE": "1",
                   "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"}
            self.proc = subprocess.Popen(
                [str(PYTHON), "-X", "faulthandler", "-u", str(WORKER)],
                stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                text=True, encoding="utf-8", errors="replace", env=env)
        proc = self.proc
        try:
            with _watchdog(proc, self.timeout) as heartbeat:
                proc.stdin.write(json.dumps(request) + "\n")
                proc.stdin.flush()
                phase = "starting"
                for line in proc.stdout:
                    try:
                        event = json.loads(line)
                    except json.JSONDecodeError:
                        event = None
                    match event:
                        case ["result", result]:
                            return result
                        case ["error", code, detail]:
                            raise InferenceError(code, detail)
                        case ["phase", phase]:
                            on_phase(phase)
                        case ["progress", step, total]:
                            if on_progress:
                                on_progress(step, total)
                        case ["text", text]:
                            if on_text:
                                on_text(text)
                        case _:
                            # An interpreter startup message is not a heartbeat.
                            print(line, file=sys.stderr, end="")
                            continue
                    heartbeat()
                code = proc.wait()
                detail = f"worker exit code {code}"
                if os.name == "nt" and code & 0x80000000:
                    detail = f"Windows exception 0x{code & 0xffffffff:08X}"
                raise InferenceError("worker_exit", f"Inference failed during {phase}: {detail}")
        except Exception:
            self.close()
            raise
        finally:
            # Only queue-owned renders perform the explicit warm-worker cleanup.
            if request.get("operation") != "talk" and not request.get("keep_alive"):
                self.close()
