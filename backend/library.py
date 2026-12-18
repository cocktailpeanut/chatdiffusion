"""Local history and the lifetime of unsent browser uploads."""
import json
import logging
import os
import re
import threading
import time
from collections import OrderedDict
from functools import lru_cache
from pathlib import Path


ID = re.compile(r"[a-f0-9]{12}")
PHOTO = re.compile(r"[a-f0-9]{12}\.png")
DRAFT_LIFETIME = 7 * 24 * 3600
# Leave room for direct lookups and recently replaced records during full scans.
HISTORY_WINDOW = 4096
MAX_CACHED_RECORD_BYTES = 8 * 1024


def uploads(entry, is_result=None):
    """Keep the original slots, including legacy turns without attachment metadata."""
    meta = entry.get("meta") or {}
    if isinstance(meta.get("attachments"), list):
        return meta["attachments"]
    refs = entry.get("reference_images")
    files = list(refs) if isinstance(refs, list) else []
    base = entry.get("init_image")
    if base and base != str(meta.get("parent")) + ".png":
        files.insert(0, base)
    # Legacy editors did not distinguish stored results from new uploads.
    if is_result:
        return [name for name in files if isinstance(name, str) and PHOTO.fullmatch(name)
                and not is_result(name[:-4])]
    return files


class VisualIndex:
    """Skip stretches of plain text after the model's recent conversation window.

    Links contain only turn IDs. Files and numbered slots are still checked live.
    A cache miss follows the actual parent, so eviction only costs extra reads.
    """
    def __init__(self):
        self.links = OrderedDict()
        self.lock = threading.Lock()

    def _link(self, key, parent):
        if parent is not None and not isinstance(parent, str):
            return
        self.links[key] = self.links.get(parent, parent)
        if len(self.links) > 2 * HISTORY_WINDOW:
            self.links.popitem(last=False)

    def _insert(self, entry):
        if not entry.get("image") and not uploads(entry):
            self._link(entry["id"], (entry.get("meta") or {}).get("parent"))

    def backfill(self, text_turns):
        """An API client may resume a saved conversation without loading the gallery."""
        with self.lock:
            for key, parent in reversed(text_turns):
                self._link(key, parent)

    def rebuild(self, entries):
        with self.lock:
            self.links.clear()
            for entry in entries:
                self._insert(entry)

    def append(self, entry):
        with self.lock:
            if entry["id"] in self.links:
                self.links.clear()
            self._insert(entry)

    def nearest(self, parent):
        with self.lock:
            return self.links.get(parent, parent) if isinstance(parent, str) else None


@lru_cache(maxsize=1)
def visual_index(directory):
    return VisualIndex()


@lru_cache(maxsize=2 * HISTORY_WINDOW)
def _read(path, mtime_ns, size):
    # Entries are atomically published and immutable. Key by file version so
    # that a user restoring or repairing a sidecar doesn't need a restart.
    return _decode(path)


def _decode(path):
    try:
        entry = json.loads(path.read_text(encoding="utf-8"))
        if (not isinstance(entry, dict) or entry.get("id") != path.stem
                or not isinstance(entry.get("created", 0), (int, float))
                or (entry.get("canvas") is not None and
                    (not isinstance(entry["canvas"], str) or not ID.fullmatch(entry["canvas"])))
                or not isinstance(entry.get("meta") or {}, dict)):
            raise ValueError("invalid history record")
        return entry
    except (ValueError, OSError) as exc:
        logging.warning("Skipping unreadable history entry %s (%s)", path.name, type(exc).__name__)
        return None


def load(directory, key):
    if not isinstance(key, str) or not ID.fullmatch(key):
        return None
    path = Path(directory) / (key + ".json")
    try:
        stat = path.stat()
    except FileNotFoundError:
        return None
    except OSError as exc:
        logging.warning("Cannot read history entry %s (%s)", key, type(exc).__name__)
        return None
    if stat.st_size > MAX_CACHED_RECORD_BYTES:
        return _decode(path)
    return _read(path, stat.st_mtime_ns, stat.st_size)


def save(directory, entry):
    path = Path(directory) / (entry["id"] + ".json")
    temp = path.with_suffix(".json.tmp")
    temp.write_text(json.dumps(entry), encoding="utf-8")
    os.replace(temp, path)
    visual_index(path.parent).append(entry)


def canvas(entry, lookup, image_exists):
    """Return the current image after this turn, including pre-canvas histories."""
    seen = set()
    while entry and entry["id"] not in seen:
        key = entry["id"]
        seen.add(key)
        if entry.get("image"):
            return key if image_exists(key) else None
        current = entry.get("canvas")
        if "canvas" in entry and (current is None or image_exists(current)):
            return current
        meta = entry.get("meta") or {}
        if meta.get("first_number", 1) == 1:
            uploads = meta.get("attachments", entry.get("reference_images"))
            if isinstance(uploads, list):
                for name in uploads:
                    if isinstance(name, str) and PHOTO.fullmatch(name) and image_exists(name[:-4]):
                        return name[:-4]
        parent = meta.get("parent")
        entry = lookup(parent) if isinstance(parent, str) else None
    return None


def history(directory):
    entries = {}
    images = set()
    records = []
    with os.scandir(directory) as files:
        for file in files:
            if PHOTO.fullmatch(file.name) and file.is_file():
                images.add(file.name[:-4])
                continue
            if not file.name.endswith(".json") or not ID.fullmatch(file.name[:-5]):
                continue
            try:
                stat = file.stat()
            except OSError as exc:
                logging.warning("Cannot read history entry %s (%s)", file.name, type(exc).__name__)
                continue
            records.append((stat.st_mtime_ns, Path(file.path), stat.st_size))
    # A sequential read of a library larger than the LRU would evict each
    # record immediately before it was needed again. Only cache the recent end.
    if len(records) > HISTORY_WINDOW:
        records.sort(reverse=True)
    for i, (mtime, path, size) in enumerate(records):
        if i < HISTORY_WINDOW and size <= MAX_CACHED_RECORD_BYTES:
            entry = _read(path, mtime, size)
        else:
            entry = _decode(path)
        if entry:
            entries[entry["id"]] = entry
    ordered = sorted(entries.values(), key=lambda e: e.get("created", 0), reverse=True)
    visual_index(Path(directory)).rebuild(reversed(ordered))
    for entry in ordered:
        if not (entry.get("image") or entry.get("action") == "branch" or
                (entry.get("action") == "chat" and entry.get("reply"))):
            continue
        meta = dict(entry.get("meta") or {})
        if not isinstance(meta.get("attachments"), list):
            meta["attachments"] = uploads(entry, entries.__contains__)
            if entry.get("init_image") and entry["init_image"] not in meta["attachments"]:
                meta["first_number"] = 2
        result = dict(entry, meta=meta, canvas=canvas(entry, entries.get, images.__contains__))
        if entry.get("image") and entry["id"] not in images:
            result.update(image=None, image_missing=True, status="done")
        missing = [name for name in meta["attachments"] if isinstance(name, str) and name[:-4] not in images]
        if missing:
            result["missing_attachments"] = missing
        yield result


def store_upload(directory, image, key, draft):
    root = Path(directory)
    root.mkdir(parents=True, exist_ok=True)
    image.save(root / (key + ".png"))
    if draft:
        (root / (key + ".draft")).touch()


def keep_uploads(directory, filenames):
    # Claim before queueing, including for failed jobs that can be retried.
    for filename in filenames:
        if isinstance(filename, str) and PHOTO.fullmatch(filename):
            (Path(directory) / (filename[:-4] + ".draft")).unlink(missing_ok=True)


def expire_drafts(directory):
    """Only at startup, before accepting requests. Never guess from unlinked PNGs."""
    cutoff = time.time() - DRAFT_LIFETIME
    for marker in Path(directory).glob("*.draft"):
        if not ID.fullmatch(marker.stem):
            continue
        try:
            if marker.stat().st_mtime < cutoff and not marker.with_suffix(".json").exists():
                marker.with_suffix(".png").unlink(missing_ok=True)
                marker.unlink()
        except OSError as exc:
            logging.warning("Cannot expire draft %s (%s)", marker.stem, type(exc).__name__)
