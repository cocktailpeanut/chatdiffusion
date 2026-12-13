// Keep coordinates in source pixels, independent of the dialog size and zoom.
function createSelectionEditor(dialog, editor) {
  const image = $("editorImage");
  const layer = $("selectionLayer");
  const box = $("selectionBox");
  const paint = $("selectionPaint");
  const brush = $("brushSize");
  const readout = document.createElement("span");
  readout.id = "brushReadout";
  readout.hidden = true;
  readout.setAttribute("aria-hidden", "true");
  brush.after(readout);
  const cursor = $("brushCursor");
  const undo = $("undoSelection");
  const clear = $("clearSelection");
  const tools = dialog.querySelectorAll("[data-tool]");
  const error = dialog.querySelector(".upload-error");
  const emptyMessage = "Finish selecting an area or choose Whole image.";
  const wholePlaceholder = editor.field.placeholder;
  const clamp = (n, min, max) => Math.max(min, Math.min(n, max));
  let tool = "whole";
  let drag = null;
  // Rectangles and brush strokes are recorded in source pixels. A null entry
  // marks Clear, so a single Undo can restore even a multi-stroke mask.
  let histories = {rect: [], brush: []};
  let history = [];
  let width = 0, height = 0;
  let focusRectangle = false;

  function updateBrush() {
    readout.textContent = brush.value + " px";
    brush.setAttribute("aria-valuetext", brush.value + " pixels on screen");
    cursor.style.width = cursor.style.height = brush.value + "px";
  }
  brush.oninput = updateBrush;
  updateBrush();

  addRegionHandles(box);

  function fit() {
    if (tool === "whole" || !image.complete || !image.naturalWidth) {
      layer.hidden = true;
      return;
    }
    const wasHidden = layer.hidden;
    // A displayed upscale shares the original's edit coordinates.
    const source = galleryItems.get(editTarget?.source);
    width = source?.width || image.naturalWidth;
    height = source?.height || image.naturalHeight;
    const scale = Math.min(image.clientWidth / width, image.clientHeight / height);
    layer.style.width = width * scale + "px";
    layer.style.height = height * scale + "px";
    const resized = tool === "brush" && (paint.width !== width || paint.height !== height);
    if (resized) {
      paint.width = width;
      paint.height = height;
    }
    layer.hidden = false;
    if (focusRectangle) {
      focusRectangle = false;
      if (!history.at(-1)) {
        history.push({x: Math.floor(width / 4), y: Math.floor(height / 4),
          width: Math.ceil(width / 2), height: Math.ceil(height / 2)});
      }
      refresh();
      box.focus({preventScroll: true});
    } else if (wasHidden || resized) {
      refresh(true);
    }
  }
  new ResizeObserver(fit).observe(image);
  image.addEventListener("load", fit);

  function showBox(rect) {
    box.hidden = !rect;
    if (!rect) return;
    box.style.left = 100 * rect.x / width + "%";
    box.style.top = 100 * rect.y / height + "%";
    box.style.width = 100 * rect.width / width + "%";
    box.style.height = 100 * rect.height / height + "%";
  }

  function draw(stroke, start = 0) {
    const ctx = paint.getContext("2d");
    ctx.strokeStyle = "#bbb";
    ctx.lineWidth = stroke.diameter;
    ctx.lineCap = "round";
    // Replay the same round-ended segments on undo, including a single tap.
    for (let i = start; i < stroke.points.length; i++) {
      ctx.beginPath();
      ctx.moveTo(...stroke.points[Math.max(0, i - 1)]);
      ctx.lineTo(...stroke.points[i]);
      ctx.stroke();
    }
  }

  function refresh(redraw = false) {
    const current = history.at(-1);
    if (error.textContent === emptyMessage && (tool === "whole" || current)) error.replaceChildren();
    undo.disabled = !history.length;
    clear.disabled = !current;
    dialog.classList.toggle("has-rectangle", tool === "rect" && !!current);
    showBox(!layer.hidden && tool === "rect" && current);
    if (redraw && !layer.hidden && tool === "brush") {
      paint.getContext("2d").clearRect(0, 0, width, height);
      for (let i = history.lastIndexOf(null) + 1; i < history.length; i++) draw(history[i]);
    }
    editor.field.placeholder = tool === "whole" ? wholePlaceholder : current
      ? "Describe the change…" : tool === "rect"
        ? "Drag to select an area…" : "Paint an area to edit…";
  }

  function choose(next, keyboard = false) {
    drag = null;
    history = histories[next] || [];
    tool = next;
    focusRectangle = keyboard && next === "rect";
    for (const button of tools) button.setAttribute("aria-pressed", String(button.dataset.tool === tool));
    dialog.classList.toggle("selecting", tool !== "whole");
    editor.refreshSettings();
    cursor.hidden = true;
    readout.hidden = brush.hidden = paint.hidden = tool !== "brush";
    if (tool !== "brush") paint.width = paint.height = 0;
    fit();
    refresh();
  }

  for (const button of tools) button.onclick = event => {
    if (tool !== button.dataset.tool || (tool === "rect" && event.detail === 0)) {
      choose(button.dataset.tool, event.detail === 0);
    }
  };
  undo.onclick = () => {
    if (drag || !history.length) return;
    history.pop();
    refresh(true);
    if (undo.disabled) dialog.querySelector('[data-tool="' + tool + '"]').focus({preventScroll: true});
  };
  clear.onclick = () => {
    if (drag || !history.at(-1)) return;
    history.push(null);
    refresh(true);
    undo.focus({preventScroll: true});
  };
  dialog.addEventListener("keydown", event => {
    if (event.key.toLowerCase() !== "z" || !(event.ctrlKey || event.metaKey) || event.shiftKey ||
        undo.disabled || !event.target.closest("#selectionTools, #selectionBox")) return;
    event.preventDefault();
    undo.click();
  });

  function position(event) {
    const r = layer.getBoundingClientRect();
    return [clamp(Math.round((event.clientX - r.left) * width / r.width), 0, width),
            clamp(Math.round((event.clientY - r.top) * height / r.height), 0, height)];
  }

  function rectangle([x, y]) {
    const [sx, sy] = drag.start;
    const rect = history.at(-1);
    const dir = drag.direction;
    if (dir === "move") {
      return {...rect, x: clamp(rect.x + x - sx, 0, width - rect.width),
                       y: clamp(rect.y + y - sy, 0, height - rect.height)};
    }
    const left = !dir ? sx : dir.includes("w") ? x : rect.x;
    const top = !dir ? sy : dir.includes("n") ? y : rect.y;
    const right = !dir || dir.includes("e") ? x : rect.x + rect.width;
    const bottom = !dir || dir.includes("s") ? y : rect.y + rect.height;
    return {x: Math.min(left, right), y: Math.min(top, bottom),
            width: Math.abs(right - left), height: Math.abs(bottom - top)};
  }

  layer.onpointerdown = event => {
    if (event.button !== 0 || drag || !event.isPrimary) return;
    event.preventDefault();
    const start = position(event);
    layer.setPointerCapture(event.pointerId);
    drag = {id: event.pointerId, start};
    if (tool === "rect") {
      drag.direction = event.target.dataset.direction || (event.target === box ? "move" : "");
    } else {
      drag.stroke = {diameter: brush.valueAsNumber * width / layer.getBoundingClientRect().width, points: [start]};
      draw(drag.stroke);
    }
  };
  layer.onpointermove = event => {
    const point = position(event);
    if (tool === "brush") {
      cursor.hidden = false;
      cursor.style.left = 100 * point[0] / width + "%";
      cursor.style.top = 100 * point[1] / height + "%";
    }
    if (drag?.id !== event.pointerId) return;
    if (tool === "rect") showBox(rectangle(point));
    else {
      drag.stroke.points.push(point);
      draw(drag.stroke, drag.stroke.points.length - 1);
    }
  };
  layer.onpointerleave = () => { cursor.hidden = true; };
  layer.onpointerup = event => {
    if (drag?.id !== event.pointerId) return;
    if (tool === "rect") {
      const rect = rectangle(position(event));
      if (rect.width && rect.height) history.push(rect);
    } else {
      drag.stroke.points.push(position(event));
      draw(drag.stroke, drag.stroke.points.length - 1);
      history.push(drag.stroke);
    }
    drag = null;
    refresh();
  };
  layer.onlostpointercapture = event => {
    if (drag?.id === event.pointerId) { drag = null; refresh(true); }
  };
  box.onkeydown = event => {
    const delta = {ArrowUp: [0, -1], ArrowDown: [0, 1], ArrowLeft: [-1, 0], ArrowRight: [1, 0]}[event.key];
    if (!delta || drag) return;
    event.preventDefault();
    const [dx, dy] = delta;
    const r = history.at(-1);
    history.push(event.shiftKey
      ? {...r, width: clamp(r.width + dx, 1, width - r.x), height: clamp(r.height + dy, 1, height - r.y)}
      : {...r, x: clamp(r.x + dx, 0, width - r.width), y: clamp(r.y + dy, 0, height - r.height)});
    refresh();
  };

  function restore(state) {
    histories = state ? structuredClone(state.histories) : {rect: [], brush: []};
    brush.value = state?.brushSize ?? brush.defaultValue;
    updateBrush();
    layer.hidden = true;
    choose(state?.tool || "whole");
  }
  return {
    snapshot() {
      if (tool === "whole" && !histories.rect.length && !histories.brush.length) return null;
      return {tool, histories: structuredClone(histories), brushSize: brush.value};
    },
    restore,
    reset() { restore(null); },
    get value() {
      if (tool === "whole") return undefined;
      if (!history.at(-1) || drag || layer.hidden) throw new Error(emptyMessage);
      if (tool === "rect") return history.at(-1);
      const mask = paint.toDataURL("image/png");
      if (mask.length > 950000) throw new Error("This brush mask is too large. Simplify the selection or use Rectangle.");
      return {mask};
    }
  };
}
