"""Explicit, resumable local installs. Only catalog entries can be downloaded or removed."""
import os
import shutil
import threading
from dataclasses import dataclass
from http.client import HTTPException
from pathlib import Path
from urllib.request import Request, urlopen

from mlx_runtime import supported
from render_process import CORE
from verify_weights import weight_ready


@dataclass(frozen=True)
class Artifact:
    name: str
    size: int
    digest: str


# MLX affine Q4, group size 64. Both backends use the existing Qwen tokenizer.
REPO = "mlx-community/Qwen3-VL-8B-Thinking-4bit"
REVISION = "e68aa09bc7df2d41ba8f96e4f12118097b61d19a"
THINKING = (
    Artifact("model-00001-of-00002.safetensors", 5353972197,
             "56edb9551f8f671f13485c5df840cbb4f6b7d4be6a9a1c897b38b024163b2db1"),
    Artifact("model-00002-of-00002.safetensors", 406693049,
             "e750560285708db8a2f8edd2c171a63e3bb4328ec9ede883aaf2c8cc339fbe10"),
)
# The Apple Silicon worker loads the checkpoint with mlx-vlm, which reads the layer sizes and the Q4
# format from the repository's configuration. ComfyUI supplies its own, so only the MLX runtime downloads it.
MAC_CONFIG = Artifact("config.json", 7140, "cb750ae5688f3df07b110381d3dd54a7f2bfa9ec5175ae11e41305b516f3059a")
DIRECTORY = CORE / "models" / "chatdiffusion" / "thinking"


def valid(path, spec):
    return not path.is_symlink() and weight_ready(path, spec.digest)


class ModelManager:
    def __init__(self, folder=DIRECTORY, files=THINKING):
        self.folder = folder
        self.files = files
        self.lock = threading.Lock()
        self.stop = threading.Event()
        self.busy = False
        self.error = None
        self.verified = None
        self.users = 0

    def _size(self, path):
        try:
            return path.stat().st_size
        except FileNotFoundError:
            return 0

    def _fingerprint(self):
        try:
            stats = [(self.folder / spec.name).stat() for spec in self.files]
        except FileNotFoundError:
            return None
        return tuple((s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns) for s in stats)

    def _check_files(self):
        if self.verified != self._fingerprint():
            self.verified = None

    def _part(self, spec):
        return self.folder / (spec.name + ".part")

    def status(self):
        with self.lock:
            total = sum(spec.size for spec in self.files)
            done = sum(min(spec.size, self._size(self.folder / spec.name) + self._size(self._part(spec)))
                       for spec in self.files)
            self._check_files()
            if not self.busy and not self.verified and not self.error and done == total:
                self._start(verify_only=True)
            state = ("downloading" if self.busy else "error" if self.error else "ready" if self.verified
                     else "paused" if done else "missing")
            return dict(state=state, received=done, total=total, error=self.error, in_use=bool(self.users))

    def change(self, action):
        with self.lock:
            if self.folder.is_symlink() or self.folder.parent.is_symlink():
                raise ValueError("The model directory cannot be a symbolic link.")
            self._check_files()
            if action == "pause":
                self.stop.set()
            elif action == "download":
                if not self.busy and not self.verified and not self.users:
                    self._start()
            elif action == "remove":
                if self.busy or self.users:
                    raise ValueError("Wait for the active download or Thinking request to finish.")
                self.verified = None
                self.error = None
                for spec in self.files:
                    (self.folder / spec.name).unlink(missing_ok=True)
                    self._part(spec).unlink(missing_ok=True)
            else:
                raise ValueError("Unknown model action.")
        return self.status()

    def acquire(self):
        with self.lock:
            self._check_files()
            if not self.verified or self.busy:
                raise ValueError("Download the Thinking model first or choose Auto.")
            self.users += 1

    def release(self):
        with self.lock:
            self.users -= 1

    def _start(self, verify_only=False):
        self.stop.clear()
        self.busy = True
        self.error = None
        threading.Thread(target=self._run, args=(verify_only,), daemon=True).start()

    def _run(self, verify_only):
        error = verified = None
        try:
            if self.folder.is_symlink() or self.folder.parent.is_symlink():
                raise ValueError("The model directory cannot be a symbolic link.")
            self.folder.mkdir(parents=True, exist_ok=True)
            for spec in self.files:
                if self.stop.is_set():
                    break
                dest = self.folder / spec.name
                if valid(dest, spec):
                    continue
                if verify_only and not self._part(spec).exists():
                    raise ValueError("Verification failed. Retry to repair the model.")
                if not verify_only:
                    dest.unlink(missing_ok=True)
                    self._receive(spec)
                if self.stop.is_set():
                    break
                part = self._part(spec)
                if not valid(part, spec):
                    part.unlink(missing_ok=True)
                    raise ValueError("Checksum mismatch. Retry to download the affected file again.")
                os.replace(part, dest)
            else:
                verified = self._fingerprint()
        except (OSError, ValueError, EOFError, HTTPException) as exc:
            error = str(exc)
        finally:
            with self.lock:
                self.busy = False
                self.error = error
                self.verified = verified

    def _receive(self, spec):
        part = self._part(spec)
        if part.is_symlink():
            raise ValueError("The partial download cannot be a symbolic link.")
        size = self._size(part)
        if size == spec.size:
            return
        if size > spec.size:
            part.unlink()
            size = 0
        if shutil.disk_usage(self.folder).free < spec.size - size:
            raise ValueError("Not enough free disk space. Free space and resume.")
        url = f"https://huggingface.co/{REPO}/resolve/{REVISION}/{spec.name}"
        request = Request(url, headers={"Range": f"bytes={size}-"} if size else {})
        with urlopen(request, timeout=45) as response:
            if response.status == 200:
                size = 0
            elif response.status != 206 or not response.headers.get("Content-Range", "").startswith(f"bytes {size}-"):
                raise ValueError("Unexpected download range. Please retry.")
            with part.open("ab" if size else "wb") as dst:
                while not self.stop.is_set():
                    chunk = response.read(2**20)
                    if not chunk:
                        if size != spec.size:
                            raise ValueError("Download interrupted. Resume to finish.")
                        return
                    size += len(chunk)
                    if size > spec.size:
                        raise ValueError("Unexpected model file size.")
                    dst.write(chunk)


thinking = ModelManager(files=THINKING + ((MAC_CONFIG,) if supported() else ()))
