// The backend owns the queue and gives each process a fresh cursor space.
// Track just unfinished jobs for scheduling, independent of library size.
function pollDelay(active) {
  if (!active.size) return 4500;
  for (const job of active.values()) {
    if (job.status === "running") {
      return job.action === "pending" || job.action === "chat" || job.phase === "reply" ? 160 : 800;
    }
  }
  // Catch the first word even if we haven't observed "running" yet.
  return active.values().next().value.action === "pending" ? 160 : 800;
}

function createJobQueue({items, imageUrl, rememberRequest, onChanges, onReady, onConnection}) {
  const active = new Map();
  let cursor = 0, instance, timer;
  let polling = false, pollAgain = false, initialized = false;

  function merge(batch, source = "queue") {
    const changes = [];
    for (const update of batch) {
      const prev = items.get(update.id);
      // A poll can beat the submission response, and saved history can be
      // newer than the queue snapshot requested just before it.
      if ((source === "submit" && prev) || (prev?.status === "done" && update.status !== "done" && source !== "history")) continue;
      // History reflects files currently on disk. The queue only knows they once existed.
      if (source === "queue" && prev?.image_missing) continue;
      const item = source === "history" ? {...update} : {...prev, ...update};
      if (item.image) {
        item.image_url = imageUrl(item.id);
        item.status = "done";
      } else if (update.action === "chat" && update.reply && !update.status) {
        item.status = "done";
      }
      if (item.status === "queued" || item.status === "running") active.set(item.id, item);
      else {
        item.canvas_pending = false;
        active.delete(item.id);
      }
      items.set(item.id, item);
      changes.push({prev, item});
    }
    // A view error must never turn an accepted POST into a failed request.
    if (changes.length) {
      try { onChanges(changes); }
      catch (err) { console.error("Could not render job updates", err); }
    }
  }

  async function read(path) {
    const response = await fetch(path, {cache: "no-store"});
    if (!response.ok) throw new Error("Could not load " + path);
    return response.json();
  }

  async function poll() {
    if (polling) { pollAgain = true; return; }
    polling = true;
    clearTimeout(timer);
    const atStart = [...active.keys()];
    let connected = false;
    try {
      let snapshot = await read("/api/jobs?after=" + cursor);
      const restarted = instance && instance !== snapshot.instance;
      if (restarted && cursor) {
        // An old cursor could omit the first jobs of a fresh server.
        snapshot = await read("/api/jobs?after=0");
      }
      const resync = restarted || snapshot.history_required;
      if (!initialized || resync) merge((await read("/api/history")).items, "history");
      if (resync) {
        const present = new Set(snapshot.items.map(item => item.id));
        const lost = atStart.filter(id => active.has(id) && !present.has(id));
        merge(lost.map(id => ({id, status:"error", canvas_pending:false,
          error:restarted ? "The server restarted before this turn finished."
                          : "This turn is no longer in the queue and has no saved result."})));
      }
      merge(snapshot.items);
      cursor = snapshot.cursor;
      instance = snapshot.instance;
      const first = !initialized || restarted;
      initialized = true;
      connected = true;
      if (first) onReady();
    } catch (err) {
      if (connected) console.error("Could not display the library", err);
    } finally {
      polling = false;
      timer = setTimeout(poll, pollAgain ? 0 : connected ? pollDelay(active) : 1500);
      pollAgain = false;
      onConnection(connected);
    }
  }

  async function enqueue(route, payload) {
    const response = await fetch("/api/" + route, {
      method: "POST", headers: {"Content-Type": "application/json", Prefer: "respond-async"},
      body: JSON.stringify(payload)
    });
    const result = await response.json();
    if (!response.ok || !result.item) throw new Error(result.error || "Could not queue this request.");
    if (route !== "branch") rememberRequest(result.item, route, payload);
    merge(result.items || [result.item], "submit");
    poll();
    return items.get(result.item.id);
  }

  return {poll, enqueue};
}
