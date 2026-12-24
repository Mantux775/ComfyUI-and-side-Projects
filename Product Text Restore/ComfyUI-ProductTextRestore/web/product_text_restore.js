// The pictures inside "Product Text Restore": after a run one per shot, framed in the colour of what happened to it.
// Where the print was not found: drag a rough box around the product and run again. The boxes are kept in the node's
// search_boxes text, "[clip] frame: x0,y0,x1,y1; ...", in pixels of the clip.
import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";

const KEY = "product_text_restore";
const CSS = `
.ptr-root { display: flex; flex-direction: column; gap: 6px; width: 100%; height: 100%; overflow: hidden;
  box-sizing: border-box; font: 12px/1.4 sans-serif; color: var(--input-text, #ddd); }
.ptr-hint { flex: none; padding: 0 2px; opacity: .85; }
.ptr-room { flex: 1; min-height: 0; display: flex; justify-content: center; }
.ptr-sheet { position: relative; flex: none; cursor: crosshair; touch-action: none; user-select: none; }
.ptr-sheet img { display: block; width: 100%; height: 100%; border-radius: 6px; pointer-events: none; }
.ptr-word { position: absolute; box-sizing: border-box; padding: 1px 6px 2px; border-radius: 0 0 6px 0;
  background: rgba(0, 0, 0, .72); font-size: 11px; line-height: 1.35; pointer-events: none; }
.ptr-box { position: absolute; box-sizing: border-box; border: 2px solid #00d8ff; pointer-events: none;
  box-shadow: 0 0 0 1px rgba(0, 0, 0, .7), inset 0 0 0 1px rgba(0, 0, 0, .7); }
.ptr-box button { position: absolute; top: -9px; right: -9px; width: 18px; height: 18px; padding: 0; border: 0;
  border-radius: 9px; background: #00d8ff; color: #000; font: bold 13px/18px sans-serif; cursor: pointer;
  pointer-events: auto; }`;

function parse(text) {
  const [, mark, rest] = /^\s*(?:\[([^\]]*)\])?([\s\S]*)$/.exec(text ?? "");
  const boxes = new Map();
  for (const part of rest.split(/[;\n]/)) {
    const [frame, box] = part.split(":");
    const v = (box ?? "").split(/[\s,]+/).filter(Boolean).map(Number);
    if (frame.trim() && v.length === 4 && v.every(Number.isFinite)) boxes.set(Number(frame), v);
  }
  return { mark: mark ?? null, boxes };
}

const format = (mark, boxes) => boxes.size === 0 ? "" : `[${mark}] ` + [...boxes].sort((a, b) => a[0] - b[0])
  .map(([frame, box]) => `${frame}: ${box.map(Math.round).join(",")}`).join("; ");

const make = (tag, name, parent) => {
  const e = document.createElement(tag);
  e.className = name;
  parent?.append(e);
  return e;
};

function shots(node) {
  const text = node.widgets?.find((w) => w.name === "search_boxes");
  if (!text) return;
  if (!document.getElementById("ptr-style")) {
    const style = make("style", "", document.head);
    style.id = "ptr-style";
    style.textContent = CSS;
  }
  const root = make("div", "ptr-root");
  const hint = make("div", "ptr-hint", root);
  const room = make("div", "ptr-room", root);
  const sheet = make("div", "ptr-sheet", room);
  const img = make("img", "", sheet);
  let data = null, ran = "", drag = null, live = null;

  const cellOf = (frame) => data.cells.find((c) => c.first <= frame && frame < c.end);
  const place = (e, x, y, w, h) => Object.assign(e.style, {
    left: `${100 * x / data.sheet[0]}%`, top: `${100 * y / data.sheet[1]}%`,
    width: `${100 * w / data.sheet[0]}%`, height: `${100 * h / data.sheet[1]}%` });

  // where the pointer is, in pixels of the sheet, however far the canvas is zoomed
  const at = (e) => {
    const r = sheet.getBoundingClientRect();
    return [(e.clientX - r.left) / r.width * data.sheet[0], (e.clientY - r.top) / r.height * data.sheet[1]];
  };

  function fit() {                                 // the sheet as large as the node leaves room for it
    if (!data) return;
    const k = Math.min(room.clientWidth / data.sheet[0], room.clientHeight / data.sheet[1]);
    if (k > 0) Object.assign(sheet.style, { width: `${data.sheet[0] * k}px`, height: `${data.sheet[1] * k}px` });
  }

  function draw() {
    sheet.style.display = data ? "" : "none";
    sheet.querySelectorAll(".ptr-box, .ptr-word").forEach((e) => e !== live && e.remove());
    if (!data) {
      hint.textContent = "Run once: every shot appears here with what happened to it. Where the print was not found, "
        + "drag a rough box around the product and run again.";
      return;
    }
    data.cells.forEach((c, i) => {
      const e = make("div", "ptr-word", sheet);
      e.textContent = `${i + 1} · ${c.text}`;
      e.title = c.time;
      Object.assign(e.style, { left: `${100 * c.x / data.sheet[0]}%`, top: `${100 * c.y / data.sheet[1]}%`,
        maxWidth: `${100 * c.w / data.sheet[0]}%`, color: c.colour });
    });
    const { boxes } = parse(text.value);
    const boxed = new Set();
    for (const [frame, [x0, y0, x1, y1]] of boxes) {
      const c = cellOf(frame);
      if (!c) continue;
      boxed.add(c);
      const e = make("div", "ptr-box", sheet), kx = c.w / data.width, ky = c.h / data.height;
      place(e, c.x + x0 * kx, c.y + y0 * ky, (x1 - x0) * kx, (y1 - y0) * ky);
      const x = make("button", "", e);
      x.textContent = "×";
      x.title = "Remove this box";
      x.addEventListener("pointerdown", (ev) => ev.stopPropagation());
      x.addEventListener("click", (ev) => {
        ev.stopPropagation();
        change(c, null);
      });
    }
    const open = data.cells.map((c, i) => c.found || boxed.has(c) ? 0 : i + 1).filter(Boolean);
    hint.textContent = text.value !== ran ? "Now run again: only the shots with a new box are searched anew."
      : open.length ? `Not found in picture ${open.join(", ")}. If the product is there: drag a rough box around it, `
        + "then run again." : "Print in the wrong place? Drag a rough box around the product there and run again.";
  }

  function change(cell, box) {                     // one box per shot: a new one replaces the old one
    const { boxes } = parse(text.value);
    for (const frame of [...boxes.keys()]) if (cellOf(frame) === cell || !cellOf(frame)) boxes.delete(frame);
    if (box) boxes.set(cell.frame, box);
    text.value = format(data.clip, boxes);
    text.callback?.(text.value);
    node.graph?.setDirtyCanvas?.(true, true);
    draw();
  }

  function show(d, fresh) {
    data = d?.cells?.length && d.image ? d : null;
    if (fresh) node.properties[KEY] = d;
    if (data) {
      const { mark } = parse(text.value);
      if (fresh && mark !== null && mark !== data.clip) text.value = "";       // drawn for another clip
      img.src = api.apiURL("/view?" + new URLSearchParams({ ...data.image, rand: Math.random() }));
      if (fresh) {                                 // room for the pictures at the node's full width
        const want = (node.size[0] - 30) * data.sheet[1] / data.sheet[0] + 24;
        const more = Math.min(want, 1100) - room.clientHeight;
        if (more > 8) node.setSize([node.size[0], node.size[1] + more]);
      }
    }
    ran = data ? data.boxes : text.value;
    draw();
    requestAnimationFrame(fit);
  }

  img.addEventListener("error", () => {            // a temp file: gone after a restart of ComfyUI
    if (!data) return;
    data = null;
    draw();
  });
  sheet.addEventListener("pointerdown", (e) => {
    if (e.button !== 0 || !data) return;
    e.preventDefault();
    e.stopPropagation();
    const [x, y] = at(e);
    const cell = data.cells.find((c) => x >= c.x && x <= c.x + c.w && y >= c.y && y <= c.y + c.h);
    if (!cell) return;
    sheet.setPointerCapture(e.pointerId);
    drag = { cell, x, y };
    live = make("div", "ptr-box", sheet);
    place(live, x, y, 0, 0);
  });
  sheet.addEventListener("pointermove", (e) => {
    if (!drag) return;
    e.stopPropagation();
    const { cell: c, x, y } = drag, p = at(e);
    const X = Math.min(Math.max(p[0], c.x), c.x + c.w), Y = Math.min(Math.max(p[1], c.y), c.y + c.h);
    drag.box = [Math.min(x, X), Math.min(y, Y), Math.abs(X - x), Math.abs(Y - y)];
    place(live, ...drag.box);
  });
  const end = (e) => {
    if (!drag) return;
    e.stopPropagation();
    const { cell: c, box: b } = drag;
    live.remove();
    drag = live = null;
    if (e.type !== "pointerup" || !b || b[2] < 0.03 * c.w || b[3] < 0.03 * c.h) return;    // a click, not a box
    const kx = data.width / c.w, ky = data.height / c.h;
    change(c, [(b[0] - c.x) * kx, (b[1] - c.y) * ky, (b[0] - c.x + b[2]) * kx, (b[1] - c.y + b[3]) * ky]);
  };
  sheet.addEventListener("pointerup", end);
  sheet.addEventListener("pointercancel", end);
  root.addEventListener("wheel", (e) => {          // zoom the canvas as everywhere else
    if (!window.LiteGraph?.vueNodesMode) app.canvas?.processMouseWheel?.(e);
  });
  new ResizeObserver(fit).observe(room);

  const widget = node.addDOMWidget("shots", KEY, root, {
    serialize: false, hideOnZoom: false, getMinHeight: () => data ? 180 : 56, getValue: () => "", setValue: () => {} });
  widget.serialize = false;
  const typed = text.callback, executed = node.onExecuted, configured = node.onConfigure;
  text.callback = function (...a) {
    const out = typed?.apply(this, a);
    draw();
    return out;
  };
  node.onExecuted = function (output, ...a) {
    executed?.call(this, output, ...a);
    if (output?.[KEY]?.[0]) show(output[KEY][0], true);
  };
  node.onConfigure = function (...a) {
    const out = configured?.apply(this, a);
    show(this.properties?.[KEY], false);
    return out;
  };
  draw();
}

app.registerExtension({
  name: "ProductTextRestore.Shots",
  nodeCreated(node) {
    if (node.comfyClass === "ProductTextRestore") shots(node);
  },
});
