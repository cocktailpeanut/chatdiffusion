// The layout canvas and image editor use the same eight resize handles.
function addRegionHandles(box) {
  for (const direction of ["nw", "n", "ne", "e", "se", "s", "sw", "w"]) {
    const handle = document.createElement("i");
    handle.dataset.direction = direction;
    handle.style.left = direction.includes("w") ? "0" : direction.includes("e") ? "100%" : "50%";
    handle.style.top = direction.includes("n") ? "0" : direction.includes("s") ? "100%" : "50%";
    handle.style.cursor = direction + "-resize";
    box.append(handle);
  }
}

function createLayoutEditor(onChange) {
  const dialog = $("layoutDialog");
  const board = $("layoutBoard");
  const button = $("layoutButton");
  const regionSelect = $("layoutRegion");
  const background = $("layoutBackground");
  const redrawButton = $("layoutRedraw");
  const error = $("layoutError");
  let saved, draft, selected, drag, redraw;

  function set(value) {
    saved = value;
    button.setAttribute("aria-pressed", String(!!value));
    const label = button.querySelector("[data-layout-label]") || button;
    label.textContent = value ? "Layout · " + value.elements.length : "Layout";
    onChange();
  }

  function regionName(region, index) {
    const text = region.type === "text";
    const name = (text ? region.text : region.desc)?.trim();
    return name || (text ? "Text " : "Object ") + (index + 1);
  }

  function place(box, [top, left, bottom, right]) {
    Object.assign(box.style, {left: left / 10 + "%", top: top / 10 + "%",
      width: (right - left) / 10 + "%", height: (bottom - top) / 10 + "%"});
  }

  function draw() {
    board.replaceChildren();
    draft.elements.forEach((region, index) => {
      const box = document.createElement("div");
      box.className = "region" + (selected === index ? " active" : "");
      box.dataset.index = index;
      place(box, region.bbox);
      const label = document.createElement("span");
      label.textContent = regionName(region, index);
      box.append(label);
      if (index === selected) addRegionHandles(box);
      if (region.color) box.style.backgroundColor = region.color + "50";
      board.append(box);
    });
  }

  function updateActions() {
    const empty = !draft.elements.length && !background.value.trim();
    $("layoutClear").hidden = empty;
    $("layoutApply").disabled = empty && !saved;
    $("layoutApply").textContent = empty && saved ? "Remove layout" : "Apply layout";
  }

  function setRedraw(active) {
    redraw = active;
    board.classList.toggle("redrawing", active);
    redrawButton.setAttribute("aria-pressed", String(active));
    redrawButton.textContent = active ? "Cancel redraw" : "Redraw";
    error.textContent = active ? "Drag to replace the selected region." : "";
  }

  function optionName(region, index) {
    const name = regionName(region, index);
    return (index + 1) + " · " + (name.length > 32 ? name.slice(0, 31) + "…" : name);
  }

  function select(index) {
    selected = index;
    setRedraw(false);
    regionSelect.replaceChildren(...draft.elements.map((r, i) => new Option(optionName(r, i), String(i))));
    regionSelect.selectedIndex = index;
    const r = draft.elements[index];
    regionSelect.hidden = !r;
    $("layoutFields").hidden = redrawButton.hidden = $("layoutRemove").hidden = !r;
    if (r) {
      $("layoutType").value = r.type;
      $("layoutDesc").value = r.desc;
      $("layoutDesc").placeholder = r.type === "text" ? "Lettering style (optional)" : "Describe the object";
      $("layoutLiteral").value = r.text || "";
      $("layoutLiteralLabel").hidden = r.type !== "text";
      $("layoutUseColor").checked = !!r.color;
      $("layoutColor").value = r.color || "#808080";
      $("layoutColor").hidden = !r.color;
    }
    updateActions();
    draw();
  }

  function add(bbox) {
    draft.elements.push({type: "obj", bbox, desc: ""});
    select(draft.elements.length - 1);
  }

  button.onclick = () => {
    draft = saved ? structuredClone(saved) : {background: "", elements: []};
    const [a, b] = dimensions();
    board.style.setProperty("--ratio", a / b);
    background.value = draft.background;
    select(draft.elements.length ? 0 : -1);
    dialog.showModal();
  };
  $("layoutCancel").onclick = () => dialog.close();
  dialog.addEventListener("close", () => { drag = null; redraw = false; });
  dialog.addEventListener("cancel", event => {
    if (redraw) { event.preventDefault(); setRedraw(false); }
  });
  background.oninput = () => { updateActions(); if (!redraw) error.textContent = ""; };
  $("layoutClear").onclick = () => {
    draft = {background: "", elements: []};
    background.value = "";
    select(-1);
    $("layoutAdd").focus();
  };
  $("layoutAdd").onclick = () => { add([250, 250, 750, 750]); $("layoutDesc").focus(); };
  $("layoutRemove").onclick = () => {
    draft.elements.splice(selected, 1);
    select(Math.min(selected, draft.elements.length - 1));
    (selected === -1 ? $("layoutAdd") : regionSelect).focus();
  };
  redrawButton.onclick = () => setRedraw(!redraw);
  regionSelect.onchange = () => select(regionSelect.selectedIndex);
  $("layoutType").onchange = e => { draft.elements[selected].type = e.target.value; select(selected); };
  function rename(key, value) {
    const region = draft.elements[selected];
    region[key] = value;
    regionSelect.options[selected].text = optionName(region, selected);
    if (!redraw) error.textContent = "";
    draw();
  }
  $("layoutDesc").oninput = e => rename("desc", e.target.value);
  $("layoutLiteral").oninput = e => rename("text", e.target.value);
  $("layoutUseColor").onchange = e => {
    draft.elements[selected].color = e.target.checked ? $("layoutColor").value : "";
    select(selected);
  };
  $("layoutColor").oninput = e => { draft.elements[selected].color = e.target.value; draw(); };

  board.onkeydown = e => {
    const region = draft.elements[selected];
    if (drag || !region || !["ArrowUp", "ArrowDown", "ArrowLeft", "ArrowRight"].includes(e.key)) return;
    e.preventDefault();
    const axis = ["ArrowLeft", "ArrowRight"].includes(e.key) ? 1 : 0;
    const step = ["ArrowUp", "ArrowLeft"].includes(e.key) ? -10 : 10;
    const box = region.bbox;
    if (e.shiftKey) {
      box[axis + 2] = Math.max(box[axis] + 1, Math.min(1000, box[axis + 2] + step));
    } else {
      const shift = Math.max(-box[axis], Math.min(1000 - box[axis + 2], step));
      box[axis] += shift;
      box[axis + 2] += shift;
    }
    place(board.children[selected], box);
  };

  function position(event) {
    const rect = board.getBoundingClientRect();
    const unit = n => Math.round(1000 * Math.min(1, Math.max(0, n)));
    return [unit((event.clientY - rect.top) / rect.height), unit((event.clientX - rect.left) / rect.width)];
  }
  board.onpointerdown = e => {
    if (drag || !e.isPrimary || e.button !== 0) return;
    e.preventDefault();
    board.setPointerCapture(e.pointerId);
    board.focus({preventScroll: true});
    const box = !redraw && e.target.closest(".region");
    if (box && Number(box.dataset.index) !== selected) select(Number(box.dataset.index));
    const region = box || redraw ? draft.elements[selected] : null;
    drag = {
      id: e.pointerId, start: position(e), box: region ? board.children[selected] : null,
      action: box ? e.target.dataset.direction || "move" : "draw",
      original: region?.bbox
    };
  };
  function dragRegion(e) {
    if (drag?.id !== e.pointerId) return;
    const [y, x] = position(e), [sy, sx] = drag.start;
    const action = drag.action;
    let bbox;
    if (action === "draw") {
      if (Math.abs(y - sy) < 8 || Math.abs(x - sx) < 8) return;
      bbox = [Math.min(y, sy), Math.min(x, sx), Math.max(y, sy), Math.max(x, sx)];
      // Opening the inspector during the first stroke would move the canvas
      // under the pointer. Preview the region until the gesture is complete.
      if (!drag.box) {
        drag.box = document.createElement("div");
        drag.box.className = "region active";
        board.append(drag.box);
      }
    } else {
      const [t, l, b, r] = drag.original;
      const clamp = (n, min, max) => Math.max(min, Math.min(max, n));
      const dy = y - sy, dx = x - sx;
      if (action === "move") {
        const vertical = clamp(dy, -t, 1000 - b), horizontal = clamp(dx, -l, 1000 - r);
        bbox = [t + vertical, l + horizontal, b + vertical, r + horizontal];
      } else {
        bbox = [action.includes("n") ? clamp(t + dy, 0, b - 1) : t,
          action.includes("w") ? clamp(l + dx, 0, r - 1) : l,
          action.includes("s") ? clamp(b + dy, t + 1, 1000) : b,
          action.includes("e") ? clamp(r + dx, l + 1, 1000) : r];
      }
    }
    place(drag.box, bbox);
    drag.bbox = bbox;
  }
  board.onpointermove = dragRegion;
  board.onpointerup = e => {
    if (drag?.id !== e.pointerId) return;
    dragRegion(e);
    if (drag.bbox && drag.original) {
      draft.elements[selected].bbox = drag.bbox;
      if (redraw) setRedraw(false);
    } else if (drag.bbox) {
      add(drag.bbox);
      $("layoutDesc").focus();
    }
    drag = null;
  };
  board.onlostpointercapture = e => {
    if (drag?.id !== e.pointerId) return;
    if (drag.bbox) draw();
    drag = null;
  };
  $("layoutApply").onclick = () => {
    if (drag) return;
    const missing = draft.elements.findIndex(r => !(r.type === "text" ? r.text : r.desc)?.trim());
    if (missing >= 0) {
      select(missing);
      const text = draft.elements[missing].type === "text";
      $("layoutError").textContent = text ? "Enter the exact lettering." : "Describe this object.";
      $(text ? "layoutLiteral" : "layoutDesc").focus();
      return;
    }
    draft.background = background.value.trim();
    if (!draft.elements.length && draft.background) {
      error.textContent = "Add a region to use this background, or describe the setting in your prompt.";
      $("layoutAdd").focus();
      return;
    }
    set(draft.elements.length ? draft : undefined);
    dialog.close();
  };
  return {set, get value() { return saved; }};
}
