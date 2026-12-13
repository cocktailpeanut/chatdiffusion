// Ideogram takes top, left, bottom, right on a 0–1000 grid.
export function layoutCaption(message, layout) {
  if (!layout || !Array.isArray(layout.elements) || !layout.elements.length ||
      typeof layout.background !== "string") throw new Error("The layout needs at least one region.");
  const elements = layout.elements.map(({type, bbox, desc, text, color}) => {
    if (!["obj", "text"].includes(type) || !Array.isArray(bbox) || bbox.length !== 4 ||
        bbox.some(n => !Number.isInteger(n) || n < 0 || n > 1000) ||
        bbox[0] >= bbox[2] || bbox[1] >= bbox[3]) throw new Error("Invalid layout region.");
    if (typeof desc !== "string" || (type === "obj" && !desc.trim())) throw new Error("Describe each object.");
    const element = {type, bbox};
    if (type === "text") {
      if (typeof text !== "string" || !text.trim()) throw new Error("Enter the lettering for each text region.");
      element.text = text;
    }
    element.desc = desc;
    if (color) {
      if (typeof color !== "string" || !/^#[0-9a-f]{6}$/i.test(color)) throw new Error("Invalid region color.");
      element.color_palette = [color.toUpperCase()];
    }
    return element;
  });
  return JSON.stringify({high_level_description: message,
    compositional_deconstruction: {background: layout.background, elements}});
}
