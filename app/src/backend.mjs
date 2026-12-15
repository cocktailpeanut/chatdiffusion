// Submit jobs to the local Ideogram 4.6 renderer and stream their progress.

const POLL_INTERVAL_MS = 800;

export class BackendClient {
  constructor(baseUrl) {
    this.baseUrl = baseUrl.replace(/\/+$/, "");
  }

  async health() {
    const res = await fetch(`${this.baseUrl}/health`);
    if (!res.ok) throw new Error(`backend responded ${res.status}`);
    return res.json();
  }

  async submit(route, payload) {
    const res = await fetch(this.baseUrl + route, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload)
    });
    if (!res.ok) {
      const data = await res.json().catch(() => ({}));
      throw Object.assign(new Error(data.error || `Backend returned ${res.status}`),
        { status: res.status, code: data.error_code, retry: data.retry });
    }
    return res.json();
  }

  // A job reports prompt tokens and sampling steps, followed by its image URL.
  async wait(job_id, { onProgress, onPhase, onText, timeoutMs = 3_600_000 } = {}) {
    const deadline = Date.now() + timeoutMs;
    let lastPhase = null;
    let lastProgress = null;
    let lastText = "";
    let delay = 200;
    for (;;) {
      await new Promise((r) => setTimeout(r, delay));
      const jobRes = await fetch(`${this.baseUrl}/job/${job_id}`);
      if (!jobRes.ok) throw new Error(`backend job lookup failed (${jobRes.status})`);
      const job = await jobRes.json();
      if (job.status === "error") {
        throw Object.assign(new Error(job.error || "Generation failed"), {code:job.error_code, retry:job.retry});
      }
      if (job.reply && job.reply !== lastText) {
        lastText = job.reply;
        onText?.(lastText);
      }
      delay = ["intent", "reply", "references", "actions"].includes(job.phase) ? 160 : POLL_INTERVAL_MS;
      if (job.status === "done") return job;
      const phase = job.phase || job.status;
      if (onPhase && phase !== lastPhase) {
        lastPhase = phase;
        lastProgress = null;
        onPhase(phase, job.stages);
      }
      const progress = job.progress;
      if (onProgress && progress && (progress.max > 0 || progress.unit === "tokens")
          && (progress.value !== lastProgress?.value || progress.max !== lastProgress?.max
              || progress.unit !== lastProgress?.unit)) {
        onProgress(progress);
        lastProgress = progress;
      }
      if (Date.now() > deadline) throw new Error("generation timed out");
    }
  }

  // Past generations, newest first (read from the backend's sidecar files).
  async history() {
    const res = await fetch(`${this.baseUrl}/history`);
    if (!res.ok) throw new Error(`backend history responded ${res.status}`);
    return (await res.json()).items || [];
  }

  // Streams the image bytes for a backend-relative image path.
  async fetchImage(imagePath, { signal } = {}) {
    const res = await fetch(`${this.baseUrl}${imagePath}`, { signal });
    if (!res.ok) throw new Error(`backend image fetch responded ${res.status}`);
    return res;
  }
}
