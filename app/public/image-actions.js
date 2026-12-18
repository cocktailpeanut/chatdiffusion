function resultImage(item, message, parent, priority) {
  const image = new Image();
  image.alt = message;
  image.loading = priority ? "eager" : "lazy";
  if (item.width && item.height) image.style.aspectRatio = item.width + " / " + item.height;
  const frame = canvasButton(image, item.id, parent, "frame");
  const retry = el("button");

  // The version strip and composer already request this small preview. Keep it
  // visible while the original loads, without starting extra requests for history.
  const preview = priority ? new Image() : null;
  if (preview) {
    image.fetchPriority = "high";
    preview.className = "result-preview";
    preview.alt = "";
    preview.onerror = () => {
      preview.remove();
      if (!retry.hidden) showFailure();
    };
    frame.append(preview);
    preview.src = thumbnailUrl(item);
  }
  function showFailure() {
    frame.hidden = !preview?.parentNode;
    retry.textContent = frame.hidden ? "Image unavailable · Try again" : "Full image unavailable · Try again";
    retry.hidden = false;
  }
  function load() {
    retry.hidden = true;
    frame.hidden = false;
    image.src = item.image_url;
  }
  image.onload = () => preview?.remove();
  image.onerror = showFailure;
  retry.onclick = load;
  load();
  return {frame, retry};
}

// Uploads download directly. Saved images get a size picker when mounted.
function imageFileControls(id, onSize) {
  const files = $("imageFiles").content.firstElementChild.cloneNode(true);
  files.querySelector("button").onclick = onSize;
  const link = files.querySelector("a");
  link.href = referenceUrl(id + ".png");
  link.download = "chatdiffusion-" + id + ".png";
  return files;
}

function retrySizeLabel({width, height}) {
  return "Retry at " + width + " × " + height + " px";
}

function bindPopoverMenu(trigger, menu, populate) {
  const available = () => Array.from(menu.querySelectorAll("button:enabled,a[href]")).filter(node => node.offsetWidth);
  menu.popover = "auto";
  trigger.popoverTargetElement = menu;
  trigger.setAttribute("aria-expanded", "false");
  menu.addEventListener("beforetoggle", event => {
    trigger.setAttribute("aria-expanded", String(event.newState === "open"));
    if (event.newState !== "open") return;
    populate?.();
    requestAnimationFrame(() => {
      if (!menu.matches(":popover-open")) return;
      const rect = trigger.getBoundingClientRect();
      const space = Math.max(rect.top, innerHeight - rect.bottom) - 13;
      menu.style.setProperty("--menu-space", space + "px");
      const left = Math.max(8, Math.min(rect.left, document.documentElement.clientWidth - menu.offsetWidth - 8));
      const top = rect.bottom + menu.offsetHeight + 13 > innerHeight ? rect.top - menu.offsetHeight - 5 : rect.bottom + 5;
      menu.style.left = left + "px";
      menu.style.top = Math.max(8, top) + "px";
      const choices = available();
      const current = choices.find(node => node.getAttribute("aria-pressed") === "true") || choices[0];
      current?.focus({preventScroll:true});
      current?.scrollIntoView({block:"nearest"});
    });
  });
  menu.addEventListener("click", event => {
    if (!event.target.closest("button,a")) return;
    menu.hidePopover();
    trigger.focus({preventScroll:true});
  }, true);
  menu.addEventListener("keydown", e => {
    if (e.key !== "ArrowDown" && e.key !== "ArrowUp") return;
    e.preventDefault();
    const choices = available();
    if (!choices.length) return;
    const i = choices.indexOf(document.activeElement);
    choices[(i + (e.key === "ArrowDown" ? 1 : -1) + choices.length) % choices.length]?.focus();
  });
}

const UPSCALE_METHODS = {
  natural: {label:"Natural", hint:"SwinIR · Preserves the original texture"},
  creative: {label:"Creative", hint:"Ideogram · Slower, may change details"},
  legacy: {label:"Real-ESRGAN", hint:"Previously saved copies"}
};
const UPSCALE_FORMATS = Object.keys(UPSCALE_METHODS).flatMap(upscale_mode =>
  [2, 4].map(factor => ({upscale_mode, factor})));
const ORIGINAL = {factor:1};

function upscaleName(item) {
  const method = UPSCALE_METHODS[item.upscale_mode] || UPSCALE_METHODS.legacy;
  return method.label + " " + item.factor + "×";
}

function upscaleLimit(item, {upscale_mode, factor}) {
  const w = item.width * factor, h = item.height * factor;
  if (upscale_mode === "creative") {
    if (Math.min(w, h) < 256) return "Too small";
    if (Math.max(w, h) > 6 * Math.min(w, h)) return "Aspect ratio";
    return w * h > 4096 ** 2 || Math.max(w, h) > 8192 ? "Too large" : "";
  }
  return w * h > 8192 ** 2 || Math.max(w, h) > 16384 ? "Too large" : "";
}

// The menu indexes actual turns by conversation, source file, method and size.
// A branch can inherit the same source photograph without sharing later results.
function createResolutions() {
  const copies = new Map(), submitting = new Set(), downloads = new Set();
  const key = (id, {upscale_mode = "legacy", factor}) => [id, upscale_mode, factor].join("/");
  const busy = item => item?.status === "queued" || item?.status === "running";
  function lookup(id, format) {
    return copies.get(key(id, format));
  }
  function refresh(id) {
    document.querySelectorAll('[data-resolution-id="' + CSS.escape(id) + '"]').forEach(node => node.refresh());
  }
  function downloadLink(item) {
    const link = el("a", "download");
    link.href = item.image_url;
    link.download = "chatdiffusion-" + item.id + ".png";
    return link;
  }
  function download(item) {
    const link = downloadLink(item);
    (dialog.open ? dialog : document.body).append(link);
    link.click();
    link.remove();
  }
  function update(item) {
    if (!item.init_image) return;
    const id = conversation.rootOf(item) + "/" + item.init_image.slice(0, -4);
    const k = key(id, item);
    const previous = copies.get(k);
    // History can arrive newest first. Ignore an older duplicate after a retry.
    if (previous && previous.id !== item.id && previous.created > item.created) return;
    copies.set(k, item);
    if (item.image_url && downloads.delete(k)) download(item);
    if (item.status === "error") downloads.delete(k);
    if (!previous || previous.status !== item.status || previous.id !== item.id) refresh(id);
  }

  function mount(item, row, chatId, link) {
    if (item.action === "upscale") {
      if (!link) return;
      link.title = "Download " + upscaleName(item) + " PNG · " + item.width + " × " + item.height;
      link.setAttribute("aria-label", link.title);
      return;
    }
    const id = chatId + "/" + item.id;
    const copy = format => format.factor === 1 ? item : lookup(id, format);
    async function request(format, save) {
      const k = key(id, format), existing = copy(format);
      if (existing?.image_url) {
        if (save) download(existing);
        else openJob(existing, true);
        return;
      }
      if (save) {
        downloads.add(k);
        $("announcer").textContent = "Preparing " + upscaleName(format) + " download";
      }
      if (busy(existing) || submitting.has(k)) {
        if (!save && existing) openJob(existing, true);
        refresh(id);
        return;
      }
      const at = navigation, fromEditor = editTarget;
      const parent = conversation.continuation(item.id, gallery.active ? null : latestId);
      submitting.add(k);
      refresh(id);
      try {
        const job = await enqueue("upscale", {image_id:item.id, parent, ...format});
        if (at !== navigation || fromEditor !== editTarget) return;
        if (fromEditor && !save) closeEditor();
        if (gallery.active || dialog.open) showQueued(job);
        else {
          // Keep text and uploads already being composed in this chat.
          if (draftKey === parent) draftKey = job.id;
          openJob(job);
        }
      } catch (err) {
        downloads.delete(k);
        if (fromEditor && fromEditor === editTarget) editor.showError(err);
        else notice("Couldn’t upscale. " + err.message);
      } finally {
        submitting.delete(k);
        refresh(id);
      }
    }
    const group = el("div", "resolution-actions");
    group.dataset.resolutionId = id;
    const sizes = el("button", "size-picker");
    const caption = el("span");
    sizes.type = "button";
    sizes.title = "Choose upscale method and size";
    sizes.append(caption, icon("down"));
    const pending = format => submitting.has(key(id, format)) || busy(copy(format));
    function menuFor(trigger, saving) {
      const menu = el("div", "result-menu size-menu");
      (trigger.closest("#editorFiles") || group).append(menu);
      bindPopoverMenu(trigger, menu, () => {
        menu.replaceChildren();
        let section;
        const formats = saving ? [ORIGINAL, ...UPSCALE_FORMATS] : UPSCALE_FORMATS;
        for (const format of formats) {
          const {upscale_mode:mode, factor} = format;
          const file = copy(format);
          const ready = !!file?.image_url;
          if (mode === "legacy" && !ready) continue;
          const method = UPSCALE_METHODS[mode];
          if (mode !== section) {
            section = mode;
            const heading = el("div", "size-heading", method.label);
            heading.append(el("small", "", method.hint));
            menu.append(heading);
          }
          const name = factor === 1 ? "Original" : factor + "×";
          const blocked = !ready && upscaleLimit(item, format);
          let label, disabled = false;
          if (blocked) {
            label = name + " · " + blocked;
            disabled = true;
          } else if (ready) {
            label = (saving ? "Download " : "View ") + name;
          } else if (pending(format)) {
            disabled = saving ? downloads.has(key(id, format)) : !busy(file);
            label = disabled ? "Preparing " + name : (saving ? "Save when ready · " : "View progress · ") + name;
          } else if (saving) {
            label = "Upscale & download " + name;
          } else {
            label = (file?.status === "error" ? "Retry " : "Upscale ") + name;
          }
          const direct = saving && ready;
          const option = direct ? downloadLink(file) : el("button");
          const dimensions = item.width * factor + " × " + item.height * factor;
          option.append(el("span", "", label), el("small", "", dimensions));
          option.setAttribute("aria-label", [method?.label, label, dimensions].filter(Boolean).join(" · "));
          if (!direct) {
            option.disabled = disabled;
            option.onclick = () => request(format, saving);
          }
          menu.append(option);
        }
      });
    }
    group.append(sizes);
    menuFor(sizes, false);
    // Only the image viewer supplies a download link.
    const save = link && el("button", "download");
    if (save) {
      save.append(...link.childNodes);
      link.replaceWith(save);
      menuFor(save, true);
    }
    row.append(group);
    group.refresh = () => {
      const working = UPSCALE_FORMATS.find(pending);
      caption.textContent = working
        ? (copy(working)?.status === "queued" ? "Queued " : "Upscaling ") + upscaleName(working)
        : "Upscale";
      if (save) {
        const preparing = UPSCALE_FORMATS.find(format => downloads.has(key(id, format)));
        save.title = preparing ? "Preparing " + upscaleName(preparing) + " PNG · Keep this tab open" : "Download PNG";
        save.setAttribute("aria-label", save.title);
        save.setAttribute("aria-busy", String(!!preparing));
      }
    };
    group.refresh();
  }
  return {lookup, update, mount};
}

// The public job omits the original mode and mask. Keep a bounded, in-memory
// copy of submitted requests. Retrying a variation would resubmit the whole batch.
const retryRequests = new Map();
function rememberRequest(item, route, payload) {
  if (route === "variations") return;
  const request = structuredClone(payload);
  // The queue has already created the chat. Retry only the image action.
  if (request.branch_origin) {
    request.parent = item.meta.parent;
    delete request.branch_origin;
  }
  if (route === "chat" || route === "edit") request.seed = item.seed;
  retryRequests.set(item.id, {route, request});
  if (retryRequests.size > 40) retryRequests.delete(retryRequests.keys().next().value);
}

function appendRecoveryActions(content, item) {
  const row = el("div", "reply-actions");
  const saved = retryRequests.get(item.id);
  if (saved && galleryItems.get(item.meta?.parent)?.status !== "error") {
    const {route, request} = saved;
    function retry(label, changes) {
      const button = el("button");
      button.textContent = label;
      button.onclick = async () => {
        const origin = openThreadId, at = navigation;
        if (submitting.has(origin) || chat.uploading) {
          notice("Wait for the current upload or request to finish.");
          return;
        }
        submitting.add(origin);
        chat.updateButton();
        button.disabled = true;
        button.textContent = "Queueing…";
        try {
          const job = await enqueue(route, {...request, ...changes, retry_of:item.retry_of});
          if (at === navigation) loadThread(chainOf(job.id), {startId: job.id});
        } catch (err) {
          if (at === navigation) chat.showError(err);
        } finally {
          submitting.delete(origin);
          chat.updateButton();
          button.disabled = false;
          button.textContent = label;
        }
      };
      row.append(button);
    }
    const smaller = item.retry;
    if (smaller) retry(retrySizeLabel(smaller), smaller.changes);
    retry("Retry");
  }
  if (savedPrompt(item)) {
    const edit = el("button", "", "Edit request");
    edit.onclick = () => reusePrompt(savedPrompt(item));
    row.append(edit);
  }
  if (row.childElementCount) content.append(row);
}

function createImageViewer(dialog) {
  const viewport = $("editorViewport");
  const image = $("editorImage");
  const tools = $("editorFiles");
  let pan = null;
  let backdropPress = null;
  let full = false;
  let direct = false;

  function updateCursor() {
    viewport.classList.toggle("pannable", full &&
      (viewport.scrollWidth > viewport.clientWidth || viewport.scrollHeight > viewport.clientHeight));
  }
  function center() {
    if (!full || !dialog.open || !image.naturalWidth) return;
    viewport.scrollLeft = (viewport.scrollWidth - viewport.clientWidth) / 2;
    viewport.scrollTop = (viewport.scrollHeight - viewport.clientHeight) / 2;
    updateCursor();
  }
  function setSize(actual) {
    full = actual;
    pan = null;
    backdropPress = null;
    dialog.classList.toggle("actual-size", full);
    const button = tools.querySelector("button");
    button.querySelector("span").textContent = full ? "Fit" : "Full size";
    button.title = full ? "Fit to the editor" : "View original pixels at 100%";
    if (full) {
      viewport.tabIndex = 0;
      viewport.setAttribute("aria-label", "Full size image. Drag or use the arrow keys to pan.");
      center();
      viewport.focus({preventScroll: true});
    } else {
      direct = false;
      viewport.removeAttribute("tabindex");
      viewport.removeAttribute("aria-label");
      viewport.scrollTo(0, 0);
      updateCursor();
    }
  }
  new ResizeObserver(updateCursor).observe(viewport);
  image.addEventListener("load", () => {
    $("editorResolution").textContent = image.naturalWidth + " × " + image.naturalHeight;
    center();
  });

  function onBackdrop(event) {
    if (event.target === dialog || event.target === viewport) return true;
    if (event.target !== image || full || !image.naturalWidth) return false;
    // In Fit mode the img element also covers the empty space around its pixels.
    const {left, top, width, height} = image.getBoundingClientRect();
    const scale = Math.min(width / image.naturalWidth, height / image.naturalHeight);
    return Math.abs(event.clientX - left - width / 2) > image.naturalWidth * scale / 2 ||
      Math.abs(event.clientY - top - height / 2) > image.naturalHeight * scale / 2;
  }

  // A pan or selection can end over the backdrop after pointer capture.
  dialog.addEventListener("pointerdown", event => {
    backdropPress = event.isPrimary && event.button === 0 && onBackdrop(event) && !dialog.querySelector(":popover-open")
      ? {x:event.clientX, y:event.clientY, target:event.target} : null;
  });
  dialog.addEventListener("pointercancel", () => { backdropPress = null; });
  dialog.addEventListener("click", event => {
    const start = backdropPress;
    backdropPress = null;
    if (!start || start.target !== event.target || Math.hypot(event.clientX - start.x, event.clientY - start.y) > 5) return;
    if (onBackdrop(event)) closeEditor();
  });

  // Keep native scrolling for touch, trackpads and keyboards. Mouse users
  // can grab the image without starting a file drag.
  viewport.addEventListener("pointerdown", event => {
    if (!full || event.target !== image || event.pointerType === "touch" || event.button !== 0 || pan) return;
    event.preventDefault();
    viewport.setPointerCapture(event.pointerId);
    pan = {id: event.pointerId, x: event.clientX + viewport.scrollLeft, y: event.clientY + viewport.scrollTop};
  });
  viewport.addEventListener("pointermove", event => {
    if (event.pointerId !== pan?.id) return;
    viewport.scrollTo(pan.x - event.clientX, pan.y - event.clientY);
  });
  viewport.addEventListener("lostpointercapture", () => { pan = null; });
  return {
    show(id, startFull) {
      direct = startFull;
      $("editorResolution").textContent = "";
      tools.replaceChildren(imageFileControls(id, () => setSize(!full)));
      setSize(startFull || full);
    },
    exitFullSize() {
      if (!full || direct) return false;
      setSize(false);
      tools.querySelector("button").focus({preventScroll: true});
      return true;
    },
    reset() {
      setSize(false);
      tools.replaceChildren();
    }
  };
}

// Saved-image tools share the conversation queue and never replace a source.
// Branching is a destination for one submission. Opening a tool or canceling
// it never writes to the library. Unsaved uploads have no history to inherit.
function createBranchOption(button) {
  let available = false, origin;
  function select(on) {
    button.setAttribute("aria-pressed", String(on));
    button.replaceChildren(icon(on ? "check" : "branch"), "Branch");
  }
  button.onclick = () => select(button.getAttribute("aria-pressed") !== "true");
  return {
    set available(value) {
      available = value;
      button.hidden = !available || !origin;
    },
    reset(source, selected = false) {
      // A saved image picked from Gallery may also be attached to a blank chat.
      const inChat = !gallery.active && galleryItems.has(openThreadId);
      origin = galleryItems.get(source)?.image_url
        ? (inChat ? openThreadId : chainOf(source)?.[0].id) : undefined;
      button.hidden = !available || !origin;
      select(selected);
    },
    get origin() {
      return !button.hidden && button.getAttribute("aria-pressed") === "true" ? origin : undefined;
    }
  };
}

function showImageJob(job, branchOrigin) {
  if (branchOrigin) openJob(job);
  else if (gallery.active) showQueued(job);
  else loadThread(chainOf(job.id), {startId:job.id});
}

function createImageActions() {
  const actions = {controls, choose, compare, seededVariation:false};
  const expand = $("expandDialog");
  const apply = $("expandApply");
  const stage = $("expandStage");
  const board = $("expandBoard");
  const source = $("expandSource");
  const preview = source.querySelector("img");
  const dims = (w, h) => w + " × " + h;
  const clamp = (v, lo, hi) => Math.max(lo, Math.min(v, hi));
  let target = null;
  let sending = false;
  let chooser = null;

  // Exploring an option (including by arrow key) never starts a render.
  function choose({title, description, choices, confirm, submit}) {
    if (chooser?.open) return;
    const panel = el("dialog", "workbench action-chooser");
    chooser = panel;
    const header = el("header");
    const heading = el("strong");
    heading.id = "actionTitle";
    heading.textContent = title;
    header.append(heading);
    const help = el("p");
    help.id = "actionDescription";
    help.textContent = description;
    panel.setAttribute("aria-labelledby", heading.id);
    panel.setAttribute("aria-describedby", help.id);
    const options = el("div", "action-options");
    options.setAttribute("role", "radiogroup");
    options.setAttribute("aria-labelledby", heading.id);
    const error = el("p");
    error.setAttribute("role", "alert");
    const footer = el("footer");
    const cancel = el("button");
    cancel.textContent = "Cancel";
    cancel.onclick = () => panel.close();
    const commit = el("button", "action-commit");
    footer.append(cancel, commit);
    panel.append(header, help, options, error, footer);
    let selected = choices.find(choice => choice.preferred && !choice.disabled) || choices.find(choice => !choice.disabled);
    for (const choice of choices) {
      if (choice.field) {
        choice.field.hidden = choice !== selected;
        choice.field.oninput = () => { error.textContent = ""; };
        choice.field.onkeydown = event => {
          if (event.key === "Enter") { event.preventDefault(); commit.click(); }
        };
        error.before(choice.field);
      }
      const label = el("label");
      const input = el("input");
      input.type = "radio";
      input.name = "image-action";
      input.value = choice.key ?? choice.value;
      input.disabled = !!choice.disabled;
      input.checked = selected === choice;
      input.onchange = () => {
        if (selected?.field) selected.field.hidden = true;
        selected = choice;
        if (selected.field) selected.field.hidden = false;
        commit.textContent = confirm(choice.value);
        error.textContent = "";
      };
      const caption = el("span");
      caption.textContent = choice.label;
      label.append(input, caption);
      options.append(label);
    }
    commit.hidden = !selected;
    if (selected) commit.textContent = confirm(selected.value);
    commit.onclick = async () => {
      if (!selected || commit.disabled) return;
      cancel.disabled = commit.disabled = true;
      options.inert = true;
      if (selected.field) selected.field.readOnly = true;
      commit.textContent = "Queueing…";
      error.textContent = "";
      try {
        if (await submit(selected.value) !== false && panel.open) panel.close();
      } catch (err) {
        error.textContent = err.message || "Unable to queue this request.";
      } finally {
        cancel.disabled = commit.disabled = false;
        options.inert = false;
        if (selected.field) selected.field.readOnly = false;
        commit.textContent = confirm(selected.value);
        if (panel.open) (selected.field || commit).focus();
      }
    };
    panel.oncancel = e => { if (commit.disabled) e.preventDefault(); };
    panel.onclose = () => {
      if (chooser === panel) chooser = null;
      panel.remove();
    };
    document.body.append(panel);
    panel.showModal();
    options.querySelector("input:checked")?.focus();
  }

  async function submit(route, item, parent, params) {
    const origin = openThreadId;
    const at = navigation;
    const fromEditor = editTarget;
    if (sending || submitting.has(origin) || (fromEditor && !gallery.canLeaveEdit())) {
      throw new Error("Wait for the current upload or request to finish.");
    }
    sending = true;
    submitting.add(origin);
    if (fromEditor) fromEditor.sending = true;
    $("expandBranch").disabled = apply.disabled = true;
    editor.updateButton();
    chat.updateButton();
    let job;
    try {
      job = await enqueue(route, {image_id: item.id, parent, ...params});
    } finally {
      sending = false;
      submitting.delete(origin);
      if (fromEditor) fromEditor.sending = false;
      $("expandBranch").disabled = apply.disabled = false;
      editor.updateButton();
      chat.updateButton();
    }
    if (route === "expand") expand.close();
    else chooser?.close();
    if (at !== navigation || fromEditor !== editTarget) return;
    if (fromEditor) closeEditor();
    showImageJob(job, params.branch_origin);
  }

  function variations(item, parent) {
    const choices = [2, 4].map(value => ({value, label: value + " random variations"}));
    const seed = el("input");
    if (actions.seededVariation) {
      seed.name = "seed";
      seed.inputMode = "numeric";
      seed.autocomplete = "off";
      seed.placeholder = "Enter seed";
      seed.setAttribute("aria-label", "Variation seed");
      choices.push({value: 1, label: "Use a seed", field: seed});
    }
    choose({
      title: "Variations",
      description: "Reuse the saved image instructions and references. The new versions appear in this chat.",
      choices,
      confirm: count => count === 1 ? "Create variation" : "Queue " + count + " variations",
      submit: count => submit("variations", item, parent, count === 1 ? {count, seed: parseSeed(seed.value, true)} : {count})
    });
  }

  function controls(item, parent, selectionEditor) {
    const row = el("div", "actions");
    const {width, height} = item;
    function button(label, title, click) {
      const node = el("button");
      node.type = "button";
      node.dataset.action = label.toLowerCase();
      node.textContent = label;
      node.title = title;
      node.setAttribute("aria-haspopup", "dialog");
      node.onclick = click;
      row.append(node);
      return node;
    }
    if (item.edit_method === "upscale" && item.init_image) {
      button("Compare", "Compare with the original", () => compare(item));
    }
    if (item.can_vary) {
      button("Variations", "Try another seed", () => variations(item, parent));
    }
    if (!galleryItems.get(item.id)?.image_url) button("Upscale", "Enlarge with SwinIR or Ideogram", () => choose({
      title: "Upscale",
      description: "Natural preserves texture with SwinIR. Creative uses Ideogram and may change details.",
      choices: UPSCALE_FORMATS.filter(f => f.upscale_mode !== "legacy").map(format => {
        const reason = upscaleLimit(item, format);
        const size = dims(width * format.factor, height * format.factor);
        return {key: format.upscale_mode + "-" + format.factor, value: format,
          disabled: !!reason, label: upscaleName(format) + " · " + (reason || size + " px")};
      }),
      confirm: format => "Upscale · " + upscaleName(format),
      submit: format => submit("upscale", item, parent, format)
    }));
    const extend = button("Expand", "Extend the canvas around the image or selected rectangle", () => {
      try {
        openExpand(item, parent, selectionEditor?.value);
      } catch (err) {
        (selectionEditor ? editor : chat).showError(err);
      }
    });
    extend.className = "expand-action";
    if (selectionEditor) {
      const whole = el("span", "expand-whole");
      whole.textContent = "Expand";
      const keep = el("span", "expand-keep");
      keep.textContent = "Keep selection & expand";
      extend.replaceChildren(whole, keep);
    }
    return row;
  }

  // Keep a fixed scale and origin during a drag. Fit the new canvas on release.
  const sides = ["left", "top", "right", "bottom"];
  const fields = {};
  let scale = 1;
  let drag = null;
  for (const side of sides) {
    const label = el("label");
    label.textContent = side[0].toUpperCase() + side.slice(1) + " (px)";
    const input = fields[side] = el("input");
    input.type = "number";
    input.name = side;
    input.min = 0;
    input.max = 8192;
    input.inputMode = "numeric";
    input.oninput = draw;
    input.onblur = () => { if (!input.value) input.value = 0; draw(); };
    label.append(input);
    $("marginFields").append(label);
  }
  function margins() {
    return Object.fromEntries(sides.map(side => [side, Number(fields[side].value)]));
  }
  function draw() {
    if (!target || !expand.open) return;
    const {width, height} = target;
    const m = margins();
    const w = width + m.left + m.right;
    const h = height + m.top + m.bottom;
    const invalid = sides.some(side => !fields[side].validity.valid);
    const tooLarge = Math.max(w, h) > 8192 || Math.min(w, h) < 256 || w * h > 4096 ** 2 || Math.max(w,h) > 6 * Math.min(w,h);
    $("expandError").textContent = invalid ? "Use whole, non-negative pixels." :
      tooLarge ? "Use 256–8192 pixels per side, up to 16 MP and a 6:1 aspect ratio." :
      w === width && h === height ? "Add space on at least one side to expand." : "";
    $("expandSize").textContent = dims(width, height) + " → " + dims(w, h) + " px";
    apply.disabled = sending || invalid || tooLarge || (w === width && h === height);
    if (invalid) return;
    if (!drag) scale = Math.min((stage.clientWidth - 44) / w, (stage.clientHeight - 44) / h);
    const left = drag ? drag.x - m.left * scale : (stage.clientWidth - w * scale) / 2;
    const top = drag ? drag.y - m.top * scale : (stage.clientHeight - h * scale) / 2;
    Object.assign(board.style, {left: left + "px", top: top + "px", width: w * scale + "px", height: h * scale + "px"});
    Object.assign(source.style, {left: m.left * scale + "px", top: m.top * scale + "px",
      width: width * scale + "px", height: height * scale + "px"});
  }
  for (const x of [-1, 0, 1]) for (const y of [-1, 0, 1]) {
    if (!x && !y) continue;
    const handle = el("div", "grip" + (!x ? " horizontal" : !y ? " vertical" : ""));
    const cursor = !x ? "ns" : !y ? "ew" : x === y ? "nwse" : "nesw";
    Object.assign(handle.style, {left: (x+1)*50 + "%", top: (y+1)*50 + "%", cursor: cursor + "-resize"});
    handle.onpointerdown = e => {
      if (drag || e.button !== 0) return;
      e.preventDefault();
      const rect = stage.getBoundingClientRect(), img = source.getBoundingClientRect();
      drag = {pointer: e.pointerId, sx: e.clientX, sy: e.clientY, x: img.left - rect.left, y: img.top - rect.top, m: margins()};
      handle.setPointerCapture(e.pointerId);
    };
    handle.onpointermove = e => {
      if (e.pointerId !== drag?.pointer) return;
      function move(side, delta) {
        fields[side].value = clamp(drag.m[side] + Math.round(delta / scale), 0, 8192);
      }
      if (x) move(x < 0 ? "left" : "right", x * (e.clientX - drag.sx));
      if (y) move(y < 0 ? "top" : "bottom", y * (e.clientY - drag.sy));
      draw();
    };
    handle.onlostpointercapture = () => { drag = null; draw(); };
    board.append(handle);
  }
  function setPadding(dw, dh) {
    fields.left.value = Math.floor(dw / 2);
    fields.right.value = Math.ceil(dw / 2);
    fields.top.value = Math.floor(dh / 2);
    fields.bottom.value = Math.ceil(dh / 2);
    draw();
  }
  function grow() {
    setPadding(Math.round(target.width / 4), Math.round(target.height / 4));
  }
  function openExpand(item, parent, selection) {
    if (selection?.mask) throw new Error("Choose Rectangle or Whole image to expand the canvas.");
    const {width, height, x = 0, y = 0} = selection || item;
    target = {item, parent, selection, width, height};
    // The preview clips the original at source-pixel coordinates. Only the
    // rectangle travels with the job, so the browser never re-encodes it.
    Object.assign(preview.style, {
      width: 100 * item.width / width + "%", height: 100 * item.height / height + "%",
      left: -100 * x / width + "%", top: -100 * y / height + "%"
    });
    preview.src = item.image_url;
    preview.alt = selection ? "Selected rectangle" : "Original image";
    $("expandTitle").textContent = selection ? "Keep selection and expand" : "Expand canvas";
    $("expandHint").textContent = selection
      ? "The rectangle stays intact. Everything around it is generated anew."
      : "The original stays intact. Only the new area will be filled.";
    apply.textContent = selection ? "Expand selection" : "Expand canvas";
    const fromEditor = editTarget?.source === item.id;
    expandBranch.reset(item.id, fromEditor && !!editBranch.origin);
    $("expandPrompt").value = fromEditor ? editor.field.value : "";
    expand.showModal();
    if (selection) {
      // Give small selections a valid initial canvas even below the model's minimum.
      const w = Math.round(width * 1.25), h = Math.round(height * 1.25);
      setPadding(Math.max(256, w, Math.ceil(h / 6)) - width, Math.max(256, h, Math.ceil(w / 6)) - height);
    } else grow();
  }
  for (const preset of expand.querySelectorAll("[data-ratio]")) {
    preset.onclick = () => {
      const {width, height} = target;
      const [a, b = 1] = preset.dataset.ratio.split("/").map(Number);
      const ratio = a / b;
      const w = Math.max(width, 256, Math.round(Math.max(height, 256) * ratio));
      const h = Math.max(height, 256, Math.round(Math.max(width, 256) / ratio));
      if (w === width && h === height) grow();
      else setPadding(w - width, h - height);
    };
  }
  $("expandGrow").onclick = grow;
  $("expandReset").onclick = () => setPadding(0, 0);
  $("expandCancel").onclick = () => { if (!sending) expand.close(); };
  expand.oncancel = e => { if (sending) e.preventDefault(); };
  expand.onclose = () => { preview.removeAttribute("src"); target = drag = null; };
  apply.onclick = async () => {
    if (apply.disabled) return;
    $("expandError").textContent = "";
    try {
      await submit("expand", target.item, target.parent, {
        selection: target.selection, margins: margins(), message: $("expandPrompt").value.trim(),
        branch_origin: expandBranch.origin
      });
    } catch (err) {
      draw();
      $("expandError").textContent = err.message;
    }
  };
  new ResizeObserver(draw).observe(stage);

  const viewer = $("compareDialog"), viewport = $("compareStage");
  const slider = $("compareSlider"), bar = $("compareBar"), zoom = $("compareZoom");
  const before = $("compareOriginal"), after = $("compareResult");
  let result = null, full = false, pan = null, dx = 0, dy = 0;
  let splitStart = 0, splitWidth = 0;
  let unavailable = "";
  viewport.setAttribute("role", "group");
  viewport.setAttribute("aria-label", "Image comparison");
  viewport.setAttribute("aria-describedby", "compareHelp");
  function redraw() {
    if (!result || !viewer.open) return;
    const {width, height} = result;
    const w = viewport.clientWidth, h = viewport.clientHeight;
    const ratio = full ? 1 : Math.min(w / width, h / height);
    const rw = width * ratio, rh = height * ratio;
    const limit = (offset, excess) => excess > 0 ? clamp(offset, -excess / 2, excess / 2) : 0;
    dx = limit(dx, rw - w);
    dy = limit(dy, rh - h);
    const x = Math.round((w - rw) / 2 + dx);
    const y = Math.round((h - rh) / 2 + dy);
    for (const img of [before, after]) {
      Object.assign(img.style, {width: rw + "px", height: rh + "px", left: x + "px", top: y + "px"});
    }
    // Map both the range and pointer to the visible image, excluding the gutters.
    splitStart = Math.max(0, x);
    splitWidth = Math.min(w, x + rw) - splitStart;
    const cut = splitStart + splitWidth * slider.value / 100;
    bar.style.left = cut + "px";
    bar.style.top = Math.max(0, y) + "px";
    bar.style.bottom = Math.max(0, h - y - rh) + "px";
    before.style.clipPath = "inset(0 " + clamp(x + rw - cut, 0, rw) + "px 0 0)";
    zoom.setAttribute("aria-pressed", String(full));
    viewport.classList.toggle("zoomed", full);
    $("compareHelp").textContent = unavailable || (full
      ? "Drag or use arrow keys to pan. Drag the divider to compare."
      : "Drag to compare. Choose 100% to inspect pixels.");
  }
  function compare(item) {
    result = item;
    unavailable = "";
    full = false;
    viewport.removeAttribute("tabindex");
    slider.value = 50;
    before.src = referenceUrl(item.init_image);
    after.src = item.image_url;
    $("compareBefore").textContent = "Original · " + dims(item.width/item.factor, item.height/item.factor);
    $("compareAfter").textContent = upscaleName(item) + " · " + dims(item.width, item.height);
    viewer.showModal();
    redraw();
  }
  viewport.onpointerdown = e => {
    if (e.button !== 0 || pan) return;
    const split = !full || Math.abs(e.clientX - bar.getBoundingClientRect().left) < 23;
    pan = {pointer: e.pointerId, split, x: e.clientX - dx, y: e.clientY - dy};
    viewport.setPointerCapture(e.pointerId);
    viewport.onpointermove(e);
  };
  viewport.onpointermove = e => {
    if (e.pointerId !== pan?.pointer) return;
    if (pan.split) slider.value = 100 * (e.clientX - viewport.getBoundingClientRect().left - splitStart) / splitWidth;
    else {
      dx = e.clientX - pan.x;
      dy = e.clientY - pan.y;
    }
    redraw();
  };
  viewport.onlostpointercapture = () => { pan = null; };
  viewport.onkeydown = e => {
    if (!full || e.target !== viewport || e.altKey || e.ctrlKey || e.metaKey) return;
    const step = e.shiftKey ? 160 : 40;
    switch (e.key) {
      case "ArrowLeft": dx += step; break;
      case "ArrowRight": dx -= step; break;
      case "ArrowUp": dy += step; break;
      case "ArrowDown": dy -= step; break;
      default: return;
    }
    e.preventDefault();
    redraw();
  };
  slider.oninput = redraw;
  zoom.onclick = () => {
    full = !full;
    if (full) {
      viewport.tabIndex = 0;
      viewport.focus({preventScroll: true});
    } else viewport.removeAttribute("tabindex");
    redraw();
  };
  $("compareClose").onclick = () => viewer.close();
  before.onerror = after.onerror = e => {
    if (!viewer.open) return;
    unavailable = e.target === before ? "The original image is unavailable." : "The upscaled image is unavailable.";
    redraw();
  };
  viewer.onclose = () => {
    result = pan = null;
    dx = dy = 0;
    before.removeAttribute("src");
    after.removeAttribute("src");
  };
  new ResizeObserver(redraw).observe(viewport);
  return actions;
}
