// Interpret only the backend's resolved image ID. A pending text turn can
// produce either a new image or a reply about the previous one.
function conversationTarget(items, id) {
  let parent = items.get(id);
  const failed = new Set();
  while (parent?.status === "error" && !failed.has(parent.id)) {
    failed.add(parent.id);
    parent = items.get(parent.meta?.parent);
  }
  if (!parent || failed.has(parent.id)) return {parentId: null, base: null, pending: false, pointed: false};
  const pending = !!parent.canvas_pending && parent.status !== "done";
  // Branch was clicked on a picture. The server treats the first message sent
  // under that link as a change to that picture, so the page may say so.
  const pointed = parent.action === "branch" && parent.meta?.side === "assistant" && !!items.get(parent.meta.source)?.image_url;
  return {parentId: parent.id, base: pending ? null : parent.canvas ?? null, pending, pointed};
}

function referencePlan({base, pending}, count, maxReferences) {
  if (pending) {
    return {firstNumber:null, notice:count ? "Waiting for the previous turn to finish before numbering these images." : ""};
  }
  const overLimit = count + Number(!!base) > maxReferences;
  return {firstNumber:base ? 2 : 1, notice:overLimit ? "Remove an image to stay within the reference limit." : ""};
}

function parseSeed(value, required = false) {
  const text = value.trim();
  if (!text && !required) return undefined;
  if (!/^\d+$/.test(text) || !Number.isSafeInteger(Number(text))) {
    throw new Error("Enter a whole-number seed from 0 to 9007199254740991.");
  }
  return Number(text);
}

// By default a whole-image edit works at the picture's own size, up to the composer's largest canvas.
// A larger picture is edited at that area in its own shape. Returns that size, or null when the
// picture keeps its own. The server applies the same rule (canvas_size in backend/engine46.py).
const EDIT_AREA = 1536 ** 2;
function editFit(width, height) {
  if (width * height <= EDIT_AREA) return null;
  const scale = Math.sqrt(EDIT_AREA / (width * height));
  return [Math.round(width * scale), Math.round(height * scale)];
}

// Only consume submitted fields that haven't changed while the POST was
// outstanding. The same operation applies to active and background drafts.
function remainingDraft(current, submitted) {
  if (!submitted) return current;
  const draft = {...current};
  if (draft.text === submitted.text) {
    draft.text = "";
    if (draft.edit_size === submitted.edit_size) draft.edit_size = "auto";
    if (draft.lora === submitted.lora) draft.lora = undefined;
    if (draft.seed === submitted.seed) draft.seed = undefined;
  }
  if (draft.mode === submitted.mode) draft.mode = "auto";
  if (draft.attachments === submitted.attachments) draft.attachments = [];
  if (draft.layout === submitted.layout) draft.layout = null;
  return draft;
}

function chainActivity(chain, ready) {
  const running = chain.find(item => item.status === "running");
  const waiting = chain.filter(item => item.status === "queued");
  const job = running || waiting[0] || chain.findLast(item => ready.has(item.id));
  return {job, waiting:waiting.length};
}

function createConversationState(byId, drafts) {
  const branchTips = new Map();

  function rootOf(item, roots = new Map(), depths = new Map()) {
    let cur = item;
    const seen = new Set();
    while (cur.action !== "branch" && !roots.has(cur.id) && byId.has(cur.meta?.parent) && !seen.has(cur.id)) {
      seen.add(cur.id);
      cur = byId.get(cur.meta.parent);
    }
    const root = roots.get(cur.id) || (byId.has(cur.meta?.variant_root) ? cur.meta.variant_root : cur.id);
    let depth = depths.get(cur.id) || 0;
    roots.set(cur.id, root);
    depths.set(cur.id, depth);
    for (const id of [...seen].reverse()) {
      roots.set(id, root);
      depths.set(id, ++depth);
    }
    return root;
  }

  // Every job is a turn, including upscales. A branch starts a separate card.
  function buildChains() {
    const roots = new Map(), depths = new Map();
    const chains = new Map();
    for (const item of byId.values()) {
      const root = rootOf(item, roots, depths);
      if (!chains.has(root)) chains.set(root, []);
      chains.get(root).push(item);
    }
    const list = [...chains.values()];
    for (const chain of list) chain.sort((a, b) =>
      (a.created || 0) - (b.created || 0) || depths.get(a.id) - depths.get(b.id));
    list.sort((a, b) => (b[b.length - 1].created || 0) - (a[a.length - 1].created || 0));
    return list;
  }

  // Chain containing a given image id (versions in created order).
  function chainOf(id) {
    if (!id) return null;
    for (const chain of buildChains()) {
      if (chain.some((i) => i.id === id)) return chain;
    }
    return null;
  }

  // A library card groups the whole tree. The conversation shows one path through it.
  function threadBranch(chain, startId, exact = false) {
    const children = new Map();
    for (const item of chain) {
      const parent = item.action === "branch" ? null : item.meta?.parent ?? null;
      if (!children.has(parent)) children.set(parent, []);
      children.get(parent).push(item);
    }
    // A regenerated first message has no parent, but still belongs to the same chat.
    const first = startId || branchTips.get("root-" + chain[0].id) || chain.at(-1).id;
    const start = (!exact && byId.get(branchTips.get(first))) || byId.get(first) || chain[0];
    let tip = start;
    // Only navigation can select a newer child. Background updates always
    // render the exact parent the user has been replying to.
    if (!exact && !drafts.has(start.id) && children.has(start.id)) {
      const descendants = new Set();
      const stack = [start];
      while (stack.length) {
        const item = stack.pop();
        if (descendants.has(item.id)) continue;
        descendants.add(item.id);
        for (const child of children.get(item.id) || []) stack.push(child);
      }
      tip = chain.findLast(item => descendants.has(item.id) && !children.has(item.id)) || start;
    }
    const path = [];
    const seen = new Set();
    for (let item = tip; item && !seen.has(item.id); item = byId.get(item.meta?.parent)) {
      path.push(item);
      if (item.action === "branch") break;
      seen.add(item.id);
    }
    return { path: path.reverse(), children };
  }

  // Only walk the exact saved ancestors. Following the original's remembered
  // tip here would leak later messages or a different image version.
  function inheritedTurns(branch) {
    const history = [];
    const seen = new Set([branch.id]);
    for (let item = byId.get(branch.meta.parent); item && !seen.has(item.id); item = byId.get(item.meta?.parent)) {
      if (item.action !== "branch") history.push(item);
      seen.add(item.id);
    }
    return history.reverse();
  }

  function select(root, path) {
    const tip = path.at(-1).id;
    branchTips.set("root-" + root, tip);
    for (const item of path) branchTips.set(item.id, tip);
  }

  // The selected image supplies pixels, while the conversation tip supplies history.
  // In Gallery, resume the selected image's own path, even if another chat is open.
  function continuation(source, activeId) {
    const tip = activeId || threadBranch(chainOf(source), source).path.at(-1).id;
    return conversationTarget(byId, tip).parentId || source;
  }

  return {buildChains, rootOf, chainOf, threadBranch, inheritedTurns, select, continuation};
}
