// Model management is independent of job submission. A pending install never
// changes the effort used by a request that has already been submitted.
const effortControls = (() => {
  const byId = id => document.getElementById(id);
  const select = byId("effort"), renderer = byId("renderer");
  const dialog = byId("modelDialog"), status = byId("modelStatus");
  const action = byId("modelAction"), remove = byId("modelRemove"), progress = byId("modelProgress");
  const labels = {
    auto: "Auto · Standard replies and 12-step images",
    fast: "Fast · Shorter replies and 6-step image previews",
    thinking: "Thinking · Deeper discussion and planning, 12-step images"
  };
  let current = "auto", version = 0, timer;

  function selectEffort(value) {
    current = select.value = value;
    select.title = labels[value];
  }

  function show(data, activate) {
    const {state, total, received, error, in_use} = data;
    const gb = bytes => (bytes / 1e9).toFixed(2) + " GB";
    const ready = state === "ready", busy = state === "downloading";
    if (ready && activate) {
      selectEffort("thinking");
      dialog.close();
      return;
    }
    if (!ready && current === "thinking") selectEffort("auto");
    progress.hidden = !busy;
    progress.max = total;
    progress.value = received;
    status.textContent = error || (ready ? "Installed locally · " + gb(total)
      : busy && received === total ? "Verifying model files…"
      : busy || received ? (busy ? "Downloading " : "Paused at ") + gb(received) + " of " + gb(total)
      : "Download " + gb(total) + " to enable Thinking on this device?");
    remove.hidden = busy || !received;
    remove.disabled = in_use;
    action.hidden = ready && current === "thinking";
    action.textContent = ready ? "Use Thinking" : busy ? "Pause" : error ? "Retry" : received ? "Resume" : "Download";
    action.disabled = busy && received === total;
    action.onclick = () => {
      if (ready) {
        selectEffort("thinking");
        dialog.close();
      } else {
        update(busy ? "pause" : "download", !busy && activate);
      }
    };
    if (busy || in_use) timer = setTimeout(() => update(null, activate), 1000);
  }

  async function update(command, activate = false) {
    clearTimeout(timer);
    const id = ++version;
    action.disabled = remove.disabled = true;
    try {
      const response = await fetch("/api/models/thinking", command ? {
        method: "POST", headers: {"Content-Type": "application/json"},
        body: JSON.stringify({action: command})
      } : {cache: "no-store"});
      const data = await response.json();
      if (id !== version || !dialog.open) return;
      if (!response.ok) throw new Error(data.error || "Model management unavailable.");
      show(data, activate);
    } catch (error) {
      if (id !== version || !dialog.open) return;
      status.textContent = error.message;
      progress.hidden = remove.hidden = true;
      action.hidden = action.disabled = false;
      action.textContent = "Check again";
      action.onclick = () => update(null, activate);
    }
  }

  function open(activate) {
    action.hidden = remove.hidden = progress.hidden = true;
    status.textContent = "Checking local files…";
    dialog.showModal();
    update(null, activate);
  }

  selectEffort("auto");
  select.onchange = () => {
    if (select.value !== "thinking") return selectEffort(select.value);
    select.value = current;
    open(true);
  };
  byId("manageModel").onclick = () => open(false);
  byId("modelClose").onclick = () => dialog.close();
  dialog.onclose = () => { ++version; clearTimeout(timer); };
  remove.onclick = () => {
    if (confirm("Remove the local Thinking files? Auto and Fast will still work.")) update("remove");
  };

  return {
    configure(features) {
      select.hidden = byId("effortSettings").hidden = !features.efforts;
      byId("rendererSetting").hidden = !features.mlx;
      if (!features.mlx) renderer.value = "comfy";
    },
    settings() {
      return select.hidden ? {} : {effort: current, renderer: renderer.value};
    }
  };
})();
