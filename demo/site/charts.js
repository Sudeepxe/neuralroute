// Small SVG charts. Each one is drawn for the current width of its container,
// so text keeps its size on a phone. All text is set with textContent.

const SVG = "http://www.w3.org/2000/svg";

export function el(tag, attributes = {}, ...children) {
  const svgTags = ["svg", "g", "line", "circle", "rect", "path", "text"];
  const node = svgTags.includes(tag) ? document.createElementNS(SVG, tag) : document.createElement(tag);
  for (const [name, value] of Object.entries(attributes)) node.setAttribute(name, value);
  node.append(...children);
  return node;
}

const tooltip = document.getElementById("tooltip");

function place(x, y) {
  const box = tooltip.getBoundingClientRect();
  tooltip.style.left = `${Math.max(8, Math.min(x + 14, innerWidth - box.width - 8))}px`;
  tooltip.style.top = `${y + box.height + 26 > innerHeight ? y - box.height - 12 : y + 16}px`;
}

/** Show a value and its label on hover and touch, and on keyboard focus unless the chart has
 *  too many marks to step through. Those charts have a table as well. */
function describe(node, value, label, focusable = true) {
  if (focusable) {
    node.setAttribute("tabindex", "0");
    node.setAttribute("aria-label", `${label}: ${value}`);
    node.setAttribute("role", "img");
  }
  const show = (x, y) => {
    tooltip.replaceChildren(el("strong", {}, value), label);
    tooltip.hidden = false;
    place(x, y);
  };
  node.addEventListener("pointermove", (e) => show(e.clientX, e.clientY));
  node.addEventListener("focus", () => {
    const box = node.getBoundingClientRect();
    show(box.left + box.width / 2, box.top + box.height / 2);
  });
  for (const event of ["pointerleave", "blur"]) node.addEventListener(event, () => (tooltip.hidden = true));
}
document.addEventListener("keydown", (e) => {
  if (e.key === "Escape") tooltip.hidden = true;
});

const drawn = new Map();
new ResizeObserver(() => {
  for (const [box, chart] of drawn) if (box.clientWidth !== chart.width) redraw(box);
}).observe(document.body);

function redraw(box) {
  const chart = drawn.get(box);
  chart.width = box.clientWidth;
  box.replaceChildren(chart.draw(Math.max(chart.width, 260)));
}

function mount(box, draw) {
  drawn.set(box, { draw, width: 0 });
  redraw(box);
}

const canvas = (width, height, label) =>
  el("svg", { viewBox: `0 0 ${width} ${height}`, width, height, role: "group", "aria-label": label });
const line = (x1, y1, x2, y2, className) => el("line", { x1, y1, x2, y2, class: className });
const text = (x, y, content, className = "", anchor = "start") =>
  el("text", { x, y, class: className, "text-anchor": anchor }, content);

function dot(svg, x, y, className, value, label) {
  svg.append(el("circle", { cx: x, cy: y, r: 6, class: className }));
  const hit = el("circle", { cx: x, cy: y, r: 13, class: "hit" });
  describe(hit, value, label);
  svg.append(hit);
}

/** Quality against cost, one labelled point per policy. */
export function scatter(box, { points, xTicks, yTicks, label, axis }) {
  mount(box, (width) => {
    const height = 340;
    const [left, right, top, bottom] = [40, width - 18, 26, height - 46];
    const svg = canvas(width, height, label);
    const x = (v) => left + (v / xTicks.at(-1)) * (right - left);
    const y = (v) => bottom - ((v - yTicks[0]) / (yTicks.at(-1) - yTicks[0])) * (bottom - top);
    for (const tick of yTicks) svg.append(line(left, y(tick), right, y(tick), "grid"), text(left - 8, y(tick) + 4, tick.toFixed(1), "", "end"));
    for (const tick of xTicks) svg.append(text(x(tick), bottom + 20, `$${tick}`, "", "middle"));
    svg.append(text(left, 12, "Mean quality"), text((left + right) / 2, height - 6, axis, "", "middle"));
    for (const p of points) dot(svg, x(p.x), y(p.y), p.className, p.text, p.name);
    // Put each label where it covers no point and no other label.
    const taken = points.map((p) => [x(p.x) - 9, y(p.y) - 9, x(p.x) + 9, y(p.y) + 9]);
    const free = ([x1, y1, x2, y2]) => x1 >= 0 && x2 <= width && taken.every((t) => x2 < t[0] || x1 > t[2] || y2 < t[1] || y1 > t[3]);
    for (const p of points.filter((q) => q.label)) {
      const [cx, cy, w] = [x(p.x), y(p.y), p.label.length * 7.8];
      const boxes = [-14, 24, -32, 42].flatMap((dy) => [cx - w / 2, cx - 8, cx - w + 8].map((left) => [left, cy + dy - 11, left + w, cy + dy + 3]));
      boxes.push([cx + 12, cy - 6, cx + 12 + w, cy + 8], [cx - 12 - w, cy - 6, cx - 12, cy + 8]);
      const spot = boxes.find(free) ?? boxes[0];
      taken.push(spot);
      svg.append(text((spot[0] + spot[2]) / 2, spot[3] - 3, p.label, "name", "middle"));
    }
    return svg;
  });
}

/** One row per item: a line from the median to the 95th percentile. */
export function ranges(box, { items, ticks, label, axis }) {
  mount(box, (width) => {
    const rowHeight = 38;
    const [left, right, bottom] = [138, width - 16, items.length * rowHeight + 6];
    const svg = canvas(width, bottom + 46, label);
    const x = (v) => left + (v / ticks.at(-1)) * (right - left);
    for (const tick of ticks) svg.append(line(x(tick), 0, x(tick), bottom, "grid"), text(x(tick), bottom + 18, `${tick} s`, "", "middle"));
    svg.append(text((left + right) / 2, bottom + 40, axis, "", "middle"));
    items.forEach((item, i) => {
      const y = i * rowHeight + 22;
      svg.append(text(left - 12, y + 5, item.name, item.strong ? "name" : "", "end"), line(x(item.low), y, x(item.high), y, "span"));
      dot(svg, x(item.low), y, "fill-a ring", item.lowText, `${item.name}, median`);
      dot(svg, x(item.high), y, "fill-b ring", item.highText, `${item.name}, 95th percentile`);
    });
    return svg;
  });
}

/** Shares of traffic over time, with a shaded period. */
export function timeline(box, { series, step, shaded, ticks, xTicks, label, axis, describeStep }) {
  mount(box, (width) => {
    const height = 320;
    const [left, right, top, bottom] = [44, width - 24, 22, height - 46];
    const svg = canvas(width, height, label);
    const steps = series[0].values.length;
    const x = (v) => left + (v / (steps * step)) * (right - left);
    const y = (v) => bottom - (v / ticks.at(-1)) * (bottom - top);
    svg.append(
      el("rect", { x: x(shaded[0]), y: top, width: x(shaded[1]) - x(shaded[0]), height: bottom - top, class: "shaded" }),
      text(x(shaded[1]) + 6, top - 8, "Outage", "name", "end"));
    for (const tick of ticks) svg.append(line(left, y(tick), right, y(tick), "grid"), text(left - 8, y(tick) + 4, `${Math.round(tick * 100)}%`, "", "end"));
    for (const tick of xTicks) svg.append(text(x(tick), bottom + 20, tick.toLocaleString("en"), "", "middle"));
    svg.append(text((left + right) / 2, height - 6, axis, "", "middle"));
    for (const { id, values } of series) {
      const d = values.map((v, i) => `${i ? "L" : "M"}${x((i + 0.5) * step)} ${y(v)}`).join("");
      svg.append(el("path", { d, class: `series stroke-${id}` }));
    }
    for (let i = 0; i < steps; i++) {
      const strip = el("rect", { x: x(i * step), y: top, width: x(step) - left, height: bottom - top, class: "hit" });
      describe(strip, ...describeStep(i), false);
      svg.append(strip);
    }
    return svg;
  });
}

/** A grid of choices: one row per task, one column per difficulty. */
export function heatmap(box, { rows, columns, marker, label, axis, onPick }) {
  mount(box, (width) => {
    const rowHeight = 30;
    const [left, right, top] = [width < 520 ? 100 : 138, width - 4, 6];
    const bottom = top + rows.length * rowHeight;
    const svg = canvas(width, bottom + 46, label);
    const w = (right - left) / columns.length;
    rows.forEach(({ name, cells }, r) => {
      const y = top + r * rowHeight;
      svg.append(text(left - 10, y + 19, name, "", "end"));
      cells.forEach((cell, c) => {
        const node = el("rect", { x: left + c * w, y, width: w - 1.5, height: rowHeight - 2, rx: 2, class: `cell ${cell.className}` });
        describe(node, cell.value, cell.label, false);
        node.addEventListener("click", () => onPick(r, c));
        svg.append(node);
        if (cell.fallback) svg.append(el("circle", { cx: left + c * w + w / 2 - 0.75, cy: y + 14, r: Math.min(3.5, w / 4), class: "mark" }));
      });
    });
    if (marker) svg.append(el("rect", { x: left + marker.column * w - 1, y: top + marker.row * rowHeight - 1, width: w + 0.5, height: rowHeight, rx: 3, class: "marker" }));
    columns.forEach((d, c) => {
      if (c % 5 === 0) svg.append(text(left + c * w + w / 2, bottom + 16, d.toFixed(2), "", "middle"));
    });
    svg.append(text((left + right) / 2, bottom + 40, axis, "", "middle"));
    return svg;
  });
}

export function table(headings, rows) {
  const cell = (tag, content, scope) => el(tag, scope ? { scope } : {}, content instanceof Node ? content : String(content));
  return el("table", {},
    el("thead", {}, el("tr", {}, ...headings.map((h) => cell("th", h, "col")))),
    el("tbody", {}, ...rows.map(([first, ...rest]) =>
      el("tr", {}, cell("th", first, "row"), ...rest.map((v) => cell("td", v))))));
}
