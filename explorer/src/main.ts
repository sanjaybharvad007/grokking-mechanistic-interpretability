/** Draws the explorer. All numbers come from data.json; nothing is computed in the browser but layout. */
import { circuitVisibleAt, dominantFrequencies, formatLoss, gini, linePath, nearestSnapshot, neuronsPerFrequency, phaseAt, scale, validate } from "./analysis.js";
import type { ExplorerData } from "./types.js";

const SVG = "http://www.w3.org/2000/svg";
const W = 560, H = 260, PAD = { l: 52, r: 12, t: 14, b: 34 };

function el<K extends keyof SVGElementTagNameMap>(tag: K, attrs: Record<string, string | number>, text?: string): SVGElementTagNameMap[K] {
  const node = document.createElementNS(SVG, tag);
  for (const [k, v] of Object.entries(attrs)) node.setAttribute(k, String(v));
  if (text !== undefined) node.textContent = text;
  return node;
}

function byId<T extends Element>(id: string): T {
  const node = document.getElementById(id);
  if (!node) throw new Error(`missing #${id}`);
  return node as unknown as T;
}

function drawCurves(svg: SVGSVGElement, data: ExplorerData, epoch: number): void {
  svg.replaceChildren();
  const h = data.history;
  const floor = 1e-7;
  const sx = scale([0, h.epoch[h.epoch.length - 1]], [PAD.l, W - PAD.r]);
  const sy = scale([floor, 20], [H - PAD.b, PAD.t], true);
  for (const tick of [1e-6, 1e-4, 1e-2, 1]) {
    svg.append(el("line", { x1: PAD.l, x2: W - PAD.r, y1: sy(tick), y2: sy(tick), class: "grid" }));
    svg.append(el("text", { x: PAD.l - 6, y: sy(tick) + 4, class: "tick", "text-anchor": "end" }, tick.toExponential(0)));
  }
  for (const [key, label] of [["memorise_epoch", "memorised"], ["grok_epoch", "generalised"]] as const) {
    const at = data[key];
    if (at === null) continue;
    svg.append(el("line", { x1: sx(at), x2: sx(at), y1: PAD.t, y2: H - PAD.b, class: "marker" }));
    svg.append(el("text", { x: sx(at) + 4, y: PAD.t + 10, class: "tick" }, label));
  }
  svg.append(el("path", { d: linePath(h.epoch, h.train_loss.map((v) => Math.max(v, floor)), sx, sy), class: "line train" }));
  svg.append(el("path", { d: linePath(h.epoch, h.test_loss.map((v) => Math.max(v, floor)), sx, sy), class: "line test" }));
  const snaps = data.snapshots;
  svg.append(el("path", { d: linePath(snaps.map((s) => s.epoch), snaps.map((s) => Math.max(s.restricted_loss, floor)), sx, sy), class: "line restricted" }));
  svg.append(el("line", { x1: sx(epoch), x2: sx(epoch), y1: PAD.t, y2: H - PAD.b, class: "cursor" }));
  svg.append(el("text", { x: (PAD.l + W - PAD.r) / 2, y: H - 6, class: "axis", "text-anchor": "middle" }, "training step"));
}

function drawSpectrum(svg: SVGSVGElement, data: ExplorerData, index: number): void {
  svg.replaceChildren();
  const spectrum = data.snapshots[index].spectrum;
  const top = Math.max(0.3, ...data.snapshots.map((s) => Math.max(...s.spectrum)));
  const sx = scale([0.5, spectrum.length + 0.5], [PAD.l, W - PAD.r]);
  const sy = scale([0, top], [H - PAD.b, PAD.t]);
  const bar = ((W - PAD.l - PAD.r) / spectrum.length) * 0.8;
  for (const tick of [0, 0.1, 0.2, 0.3]) {
    svg.append(el("line", { x1: PAD.l, x2: W - PAD.r, y1: sy(tick), y2: sy(tick), class: "grid" }));
    svg.append(el("text", { x: PAD.l - 6, y: sy(tick) + 4, class: "tick", "text-anchor": "end" }, `${Math.round(tick * 100)}%`));
  }
  spectrum.forEach((share, i) => {
    const k = i + 1;
    const key = data.key_frequencies.includes(k);
    svg.append(el("rect", { x: sx(k) - bar / 2, y: sy(share), width: bar, height: sy(0) - sy(share), class: key ? "bar key" : "bar" }));
    if (key) svg.append(el("text", { x: sx(k), y: H - PAD.b + 12, class: "tick", "text-anchor": "middle" }, String(k)));
  });
  svg.append(el("text", { x: (PAD.l + W - PAD.r) / 2, y: H - 6, class: "axis", "text-anchor": "middle" }, "frequency k (key frequencies labelled)"));
}

function render(data: ExplorerData, index: number): void {
  const snap = data.snapshots[index];
  drawCurves(byId<SVGSVGElement>("curves"), data, snap.epoch);
  drawSpectrum(byId<SVGSVGElement>("spectrum"), data, index);
  const set = (id: string, text: string) => (byId<HTMLElement>(id).textContent = text);
  set("epoch", String(snap.epoch));
  set("phase", phaseAt(data, snap.epoch));
  set("train-loss", formatLoss(snap.train_loss));
  set("test-loss", formatLoss(snap.test_loss));
  set("restricted-loss", formatLoss(snap.restricted_loss));
  set("test-acc", `${(100 * snap.test_acc).toFixed(1)}%`);
  set("key-share", `${(100 * snap.key_share).toFixed(1)}%`);
  set("clock", `${(100 * snap.clock_explained).toFixed(1)}%`);
  set("gini", gini(snap.spectrum).toFixed(3));
  set("dominant", dominantFrequencies(snap.spectrum).join(", ") || "none yet");
}

async function start(): Promise<void> {
  const data = (await (await fetch("data.json")).json()) as ExplorerData;
  const problems = validate(data);
  if (problems.length) throw new Error(`data.json is not usable: ${problems.join("; ")}`);
  const slider = byId<HTMLInputElement>("slider");
  slider.max = String(data.snapshots.length - 1);
  slider.addEventListener("input", () => render(data, Number(slider.value)));
  byId<HTMLElement>("task").textContent = `a ${data.operation === "add" ? "+" : data.operation} b mod ${data.p}, trained on ${Math.round(100 * data.train_fraction)}% of all pairs`;
  const visible = circuitVisibleAt(data.snapshots);
  byId<HTMLElement>("headline").textContent = visible !== null && data.grok_epoch !== null
    ? `By step ${visible.epoch} the clock already explains half of the logit variance, while held-out accuracy is only ${Math.round(100 * visible.test_acc)}%. Held-out accuracy reaches 99% at step ${data.grok_epoch}.`
    : "This run did not generalise within its budget.";
  const counts = neuronsPerFrequency(data.neurons.best_frequency, data.neurons.best_share);
  byId<HTMLElement>("neurons").textContent = [...counts.entries()].map(([k, n]) => `frequency ${k}: ${n} neurons`).join(" · ");
  const first = nearestSnapshot(data.snapshots, data.memorise_epoch ?? 0);
  slider.value = String(first);
  render(data, first);
}

start().catch((error: unknown) => {
  byId<HTMLElement>("headline").textContent = `Could not load the explorer: ${error instanceof Error ? error.message : String(error)}`;
});
