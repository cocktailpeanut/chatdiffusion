// Interpret only the backend's resolved image ID. A pending text turn can
// produce either a new image or a reply about the previous one.
function conversationTarget(items, id) {
  let parent = items.get(id);
  const failed = new Set();
  while (parent?.status === "error" && !failed.has(parent.id)) {
    failed.add(parent.id);
    parent = items.get(parent.meta?.parent);
  }
  if (!parent || failed.has(parent.id)) return {parentId: null, base: null, pending: false};
  const pending = !!parent.canvas_pending && parent.status !== "done";
  return {parentId: parent.id, base: pending ? null : parent.canvas ?? null, pending};
}

function referencePlan({base, pending}, count, maxReferences) {
  if (pending) {
    return {firstNumber:null, notice:count ? "Waiting for the previous turn to finish before numbering these images." : ""};
  }
  const overLimit = count + Number(!!base) > maxReferences;
  return {firstNumber:base ? 2 : 1, notice:overLimit ? "Remove an image to stay within the reference limit." : ""};
}

// Labels and display messages are presentation only. The server resolves the
// instruction and files against the parent turn when an action is clicked.
function replyButtons(item) {
  const buttons = [];
  for (const action of item.suggested_actions || []) {
    if (action.type === "select_image") {
      const id = action.image_id;
      const label = "Image " + (buttons.length + 1);
      buttons.push({label, thumbnail:id + ".png", request:{message:label, mode:"auto", choice_id:id}});
    } else if (action.type === "edit" || action.type === "generate") {
      const edit = action.type === "edit";
      buttons.push({
        label:edit ? "Apply changes" : "Generate image",
        preview:action.instruction === item.reply ? null : action.instruction,
        request:{message:edit ? "Apply those changes." : "Generate it.", mode:action.type, accept_offer:true}
      });
    }
  }
  return buttons;
}

// Only consume submitted fields that haven't changed while the POST was
// outstanding. The same operation applies to active and background drafts.
function remainingDraft(current, submitted) {
  if (!submitted) return current;
  const draft = {...current};
  if (draft.text === submitted.text) {
    draft.text = "";
    if (draft.edit_size === submitted.edit_size) draft.edit_size = "original";
    if (draft.lora === submitted.lora) draft.lora = undefined;
  }
  if (draft.mode === submitted.mode) draft.mode = "auto";
  if (draft.attachments === submitted.attachments) draft.attachments = [];
  if (draft.layout === submitted.layout) draft.layout = null;
  return draft;
}

function createConversationState(byId, sourceOf, drafts) {
  const branchTips = new Map();

  // Group items into edit chains via meta.parent; one card per chain.
  function buildChains() {
    const roots = new Map();
    const depths = new Map();
    const rootOf = (item) => {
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
    };
    const chains = new Map();
    const parents = new Set(Array.from(byId.values(), item => item.meta?.parent));
    for (const item of byId.values()) {
      // Old upscales that became branches must keep their own place in the thread.
      if (byId.has(sourceOf(item)) && !parents.has(item.id)) continue;
      const root = rootOf(item);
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

  return {buildChains, chainOf, threadBranch, inheritedTurns, select};
}
