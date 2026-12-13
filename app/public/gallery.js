// Image browsing shares the chat's history and job queue. Switching views
// never rebuilds the conversation, changes its branch, or saves a new draft.
function createGallery() {
  const pane = $("gallery");
  const grid = $("galleryGrid");
  const scroll = $("galleryScroll");
  const search = $("gallerySearch");
  const stack = $("stackVersions");
  const stackIcon = stack.querySelector("svg");
  const modes = el("div", "gallery-modes");
  const all = el("button", "", "All images");
  all.id = "allImages";
  modes.setAttribute("role", "group");
  modes.setAttribute("aria-label", "Gallery view");
  stack.before(modes);
  stack.textContent = "By chat";
  stack.title = "Show the latest matching image from each chat";
  modes.append(stack, all);

  const nav = $("galleryNav");
  const previous = $("previousImage");
  const next = $("nextImage");
  const position = el("span");
  position.id = "galleryPosition";
  position.setAttribute("aria-live", "polite");
  const arrows = el("div", "gallery-results");
  arrows.append(previous, position, next);
  const strip = $("galleryVersions");
  const family = el("div", "gallery-family");
  const label = el("span", "gallery-family-label");
  const versionsToggle = el("button","versions-toggle");
  versionsToggle.setAttribute("aria-controls","galleryVersions");
  versionsToggle.setAttribute("aria-expanded","false");
  versionsToggle.onclick = () => {
    const expanded = family.classList.toggle("expanded");
    versionsToggle.setAttribute("aria-expanded",String(expanded));
    if (expanded) strip.querySelector("[aria-current]")?.scrollIntoView({block:"nearest", inline:"center"});
  };
  family.append(label, strip);
  nav.append(versionsToggle, arrows, family);

  let stacked = localStorage.getItem("ideograph.stack") !== "0";
  let results = [];
  let families = new Map();
  let tiles = new Map();
  let browsing;

  function updateMode() {
    stack.setAttribute("aria-pressed", String(stacked));
    all.setAttribute("aria-pressed", String(!stacked));
    const unit = stacked ? "chat" : "image";
    previous.setAttribute("aria-label", "Previous " + unit);
    next.setAttribute("aria-label", "Next " + unit);
    previous.title = "Previous " + unit + " (←)";
    next.title = "Next " + unit + " (→)";
  }
  updateMode();

  function show(gallery, choosing = false) {
    $("sourceNotice").hidden = !choosing;
    $("openInChat").querySelector("span").textContent = choosing ? "Use image" : "Open in chat";
    $("workspace").classList.toggle("show-gallery", gallery);
    $("center").inert = gallery;
    pane.inert = !gallery;
    $("chatTab").setAttribute("aria-pressed", String(!gallery));
    $("galleryTab").setAttribute("aria-pressed", String(gallery));
    if (!gallery && ready.size) {
      for (const id of ready) if ($("turn-" + id)) ready.delete(id);
      renderLibrary($("gsearch").value.trim().toLowerCase());
    }
    if (gallery && !results.length) showEmpty(!!search.value.trim());
    syncLibrary();
  }
  $("chatTab").onclick = () => show(false);
  $("galleryTab").onclick = () => show(true);
  $("cancelSource").onclick = () => {
    show(false);
    $("chooseGallery").focus();
  };
  function clearSearch() {
    search.value = "";
    refresh(true);
    search.focus({preventScroll: true});
  }
  document.addEventListener("keydown", event => {
    if (event.key !== "Escape" || pane.inert || event.defaultPrevented || event.isComposing ||
        document.querySelector("dialog[open]") || event.target.closest("#library")) return;
    event.preventDefault();
    if (search.value) return clearSearch();
    show(false);
    $("chatTab").focus({preventScroll: true});
  });

  function showEmpty(filtered) {
    const empty = $("galleryEmpty");
    empty.hidden = results.length > 0;
    if (empty.hidden) return;
    if (!historyLoaded) {
      empty.textContent = "Loading images…";
      return;
    }
    const action = el("button", "gallery-empty-action", filtered ? "Clear search" : "Create an image");
    action.onclick = filtered ? clearSearch : () => {
      $("newCreation").click();
      input.focus();
    };
    empty.replaceChildren(filtered ? "No matching images." : "Images you create in chat will appear here.", action);
  }

  function thumbnail(item) {
    const img = new Image();
    img.loading = "lazy";
    img.decoding = "async";
    img.alt = savedPrompt(item) || "Generated image";
    img.src = thumbnailUrl(item);
    return img;
  }

  function createTile(item) {
    const tile = el("button", "gallery-tile");
    tile.dataset.id = item.id;
    tile.style.setProperty("--ratio", item.width && item.height ? item.width / item.height : 1);
    tile.setAttribute("aria-haspopup", "dialog");
    tile.title = savedPrompt(item);
    tile.append(thumbnail(item));
    tile.onclick = () => {
      // Keep both navigation orders stable if a render finishes mid-preview.
      browsing = {results, families, filtered: !!search.value.trim()};
      preview(results.findIndex(result => result.id === item.id));
    };
    return tile;
  }

  function refresh(reset = false) {
    const query = search.value.trim().toLowerCase();
    results = [];
    families = new Map();
    for (const chain of buildChains()) {
      const versions = [];
      const matching = new Set();
      for (const item of chain) {
        // Propagate a match through intervening chat turns without creating
        // thumbnails or counting them as image versions.
        if (query && !matching.has(item.meta?.parent) &&
            ![savedPrompt(item), item.meta?.render_prompt, item.reply].some(text => text?.toLowerCase().includes(query))) continue;
        matching.add(item.id);
        if (!item.image_url) continue;
        versions.push(item);
        families.set(item.id, versions);
      }
      if (!versions.length) continue;
      if (stacked) results.push(versions.at(-1));
      else results.push(...versions);
    }
    results.sort((a, b) => b.created - a.created);
    const count = families.size;
    const chats = results.length + (results.length === 1 ? " chat" : " chats");
    $("galleryCount").textContent = (stacked && count ? chats + " · " : "") +
      count + (query ? count === 1 ? " match" : " matches" : count === 1 ? " image" : " images");
    showEmpty(!!query);

    const updated = new Map();
    for (const item of results) {
      const tile = tiles.get(item.id) || createTile(item);
      const n = families.get(item.id).length;
      const badge = tile.querySelector(".version-count");
      if (stacked && n > 1) {
        const label = badge || el("span", "version-count");
        label.replaceChildren(String(n), el("span", "", "versions"));
        if (stackIcon) label.prepend(stackIcon.cloneNode(true));
        if (!badge) tile.append(label);
      } else {
        badge?.remove();
      }
      updated.set(item.id, tile);
    }
    // Keep the first surviving row in place even when a stack gets a new cover.
    const top = scroll.getBoundingClientRect().top;
    const anchor = !reset && scroll.scrollTop > 0 &&
      [...grid.children].find(tile => updated.has(tile.dataset.id) && tile.getBoundingClientRect().bottom > top);
    const offset = anchor && anchor.getBoundingClientRect().top;
    const focused = grid.contains(document.activeElement) && document.activeElement.dataset.id;
    tiles = updated;
    grid.replaceChildren(...tiles.values());
    if (reset) scroll.scrollTop = 0;
    else if (anchor) scroll.scrollTop += anchor.getBoundingClientRect().top - offset;
    if (focused) tileFor(focused)?.focus({preventScroll: true});
  }

  function tileFor(id) {
    return tiles.get(id) || tiles.get(families.get(id)?.at(-1)?.id);
  }

  function setMode(byChat) {
    if (stacked === byChat) return;
    stacked = byChat;
    localStorage.setItem("ideograph.stack", stacked ? "1" : "0");
    updateMode();
    refresh(true);
  }
  stack.onclick = () => setMode(true);
  all.onclick = () => setMode(false);
  search.oninput = () => refresh(true);
  search.onkeydown = event => {
    if (event.key === "ArrowDown" && !event.isComposing && grid.firstElementChild) {
      event.preventDefault();
      grid.firstElementChild.focus();
    }
  };
  grid.onkeydown = event => {
    if (event.altKey || event.ctrlKey || event.metaKey || event.isComposing) return;
    const tile = event.target.closest(".gallery-tile");
    if (!tile) return;
    let target = {ArrowLeft: tile.previousElementSibling, ArrowRight: tile.nextElementSibling,
      Home: grid.firstElementChild, End: grid.lastElementChild}[event.key];
    if (event.key === "ArrowUp" || event.key === "ArrowDown") {
      // Rows have different widths and tile counts. Aim for the nearest center.
      const up = event.key === "ArrowUp";
      const sibling = up ? "previousElementSibling" : "nextElementSibling";
      const center = node => node.offsetLeft + node.offsetWidth / 2;
      const x = center(tile);
      let node = tile[sibling];
      while (node && node.offsetTop === tile.offsetTop) node = node[sibling];
      target = node || (up && search);
      while (node && node.offsetTop === target.offsetTop) {
        if (Math.abs(center(node) - x) < Math.abs(center(target) - x)) target = node;
        node = node[sibling];
      }
    }
    if (!target) return;
    event.preventDefault();
    target.focus();
  };

  function canLeaveEdit() {
    return !editTarget?.sending;
  }

  function preview(index, item = browsing.results[index]) {
    if (!item || (dialog.open && !canLeaveEdit())) return;
    const focused = document.activeElement;
    const inStrip = strip.contains(focused);
    const versions = browsing.families.get(item.id);
    browsing.index = index;
    browsing.id = item.id;
    nav.hidden = false;
    position.textContent = (stacked ? "Chat " : "Image ") + (index + 1) + " / " + browsing.results.length;
    previous.disabled = index === 0;
    next.disabled = index === browsing.results.length - 1;
    family.hidden = versions.length < 2;
    versionsToggle.hidden = family.hidden;
    versionsToggle.textContent = (browsing.filtered ? "Matches " : "Versions ") + versions.length;
    if (!dialog.open || family.hidden) {
      family.classList.remove("expanded");
      versionsToggle.setAttribute("aria-expanded","false");
    }
    strip.replaceChildren();
    let current;
    if (!family.hidden) {
      label.textContent = (browsing.filtered ? "Matches · " : "Versions · ") + versions.length;
      for (let i = versions.length - 1; i >= 0; i--) {
        const version = versions[i];
        const button = el("button");
        const name = browsing.filtered ? "Match " + (versions.length - i) : "Version " + (i + 1);
        button.title = name + " · " + (savedPrompt(version) || "Generated image");
        button.setAttribute("aria-label", button.title);
        if (item.id === version.id) {
          button.setAttribute("aria-current", "true");
          current = button;
        } else button.tabIndex = -1;
        button.append(thumbnail(version));
        button.onclick = () => {
          if (item.id === version.id) return;
          // A different version belongs to the same tile in By chat mode.
          const target = stacked ? index : browsing.results.findIndex(v => v.id === version.id);
          preview(target, version);
        };
        strip.append(button);
      }
    }
    openImage(tileFor(item.id), item.image_url, savedPrompt(item), item.id, item.id);
    current?.scrollIntoView({block: "nearest", inline: "center"});
    if (dialog.classList.contains("actual-size")) return;
    const restore = inStrip ? current : nav.contains(focused) && !focused.disabled ? focused : null;
    (restore || $("openInChat")).focus({preventScroll: true});
  }

  previous.onclick = () => preview(browsing.index - 1);
  next.onclick = () => preview(browsing.index + 1);
  dialog.addEventListener("keydown", event => {
    if (nav.hidden || event.target.closest("dialog") !== dialog || event.defaultPrevented || event.isComposing || event.altKey || event.ctrlKey || event.metaKey ||
        event.target.closest("textarea, input, select, [contenteditable], [role=menu], #selectionBox, #editorViewport[tabindex]")) return;
    if (event.key === "ArrowLeft" || event.key === "ArrowRight") {
      event.preventDefault();
      const left = event.key === "ArrowLeft";
      if (strip.contains(event.target)) {
        const adjacent = left ? event.target.previousElementSibling : event.target.nextElementSibling;
        adjacent?.click();
      } else preview(browsing.index + (left ? -1 : 1));
    }
  });
  dialog.addEventListener("close", () => {
    if (!browsing || dialog.open) return;
    const tile = tileFor(browsing.id);
    browsing = null;
    if (pane.inert || !tile) return;
    tile.focus({preventScroll: true});
    tile.scrollIntoView({block: "nearest"});
  });
  $("openInChat").onclick = () => {
    if (!canLeaveEdit()) return;
    const id = editTarget.source;
    const choosing = !$("sourceNotice").hidden;
    closeEditor();
    show(false);
    if (choosing) {
      const image = galleryItems.get(id);
      chat.setAttachments([{id, name: savedPrompt(image), width: image.width, height: image.height}]);
      input.focus();
      return;
    }
    loadThread(chainOf(id), {startId: id, focusTurn: id});
  };
  return {refresh, canLeaveEdit, showChat: () => show(false), chooseSource() {
    show(true,true);
    search.focus();
  }, get active() { return !pane.inert; }};
}
