/** Pure functions behind the explorer. No DOM here, so they can be tested under Node. */
import type { ExplorerData, Phase, Snapshot } from "./types.js";

/** Index of the snapshot whose epoch is closest to `epoch` (ties go to the earlier one). */
export function nearestSnapshot(snapshots: Snapshot[], epoch: number): number {
  if (snapshots.length === 0) throw new Error("no snapshots");
  let best = 0;
  for (let i = 1; i < snapshots.length; i++) {
    if (Math.abs(snapshots[i].epoch - epoch) < Math.abs(snapshots[best].epoch - epoch)) best = i;
  }
  return best;
}

/**
 * Which phase of training is `epoch` in?
 * Memorisation ends when training accuracy saturates; the circuit then forms
 * while test loss stays high; cleanup is the short window in which test loss
 * collapses, taken here as the last `cleanupShare` of the wait before generalisation.
 */
export function phaseAt(data: Pick<ExplorerData, "memorise_epoch" | "grok_epoch">, epoch: number, cleanupShare = 0.25): Phase {
  const { memorise_epoch: mem, grok_epoch: grok } = data;
  if (mem === null || epoch < mem) return "memorisation";
  if (grok === null) return "circuit formation";
  if (epoch >= grok) return "generalised";
  return epoch >= grok - cleanupShare * (grok - mem) ? "cleanup" : "circuit formation";
}

/** Gini coefficient of non-negative values: 0 when all equal, near 1 when one value holds everything. */
export function gini(values: number[]): number {
  const sorted = [...values].sort((a, b) => a - b);
  const total = sorted.reduce((s, v) => s + v, 0);
  if (sorted.length === 0 || total <= 0) return 0;
  const n = sorted.length;
  let weighted = 0;
  sorted.forEach((v, i) => (weighted += (i + 1) * v));
  return (2 * weighted) / (n * total) - (n + 1) / n;
}

/** Frequencies (1-based) holding at least `minShare` of the norm, largest first. */
export function dominantFrequencies(spectrum: number[], minShare = 0.05): number[] {
  return spectrum
    .map((share, i) => ({ k: i + 1, share }))
    .filter((f) => f.share >= minShare)
    .sort((a, b) => b.share - a.share)
    .map((f) => f.k);
}

/** How many neurons respond mainly to each frequency, counting only neurons at or above `threshold`. */
export function neuronsPerFrequency(bestFrequency: number[], bestShare: number[], threshold = 0.85): Map<number, number> {
  const counts = new Map<number, number>();
  bestFrequency.forEach((k, i) => {
    if (bestShare[i] >= threshold) counts.set(k, (counts.get(k) ?? 0) + 1);
  });
  return new Map([...counts.entries()].sort((a, b) => a[0] - b[0]));
}

/** First snapshot at which the clock explains at least `level` of the logit variance. Null if it never does. */
export function circuitVisibleAt(snapshots: Snapshot[], level = 0.5): Snapshot | null {
  return snapshots.find((s) => s.clock_explained >= level) ?? null;
}

/** Linear or logarithmic map from a data range onto a pixel range. */
export function scale(domain: [number, number], range: [number, number], log = false): (v: number) => number {
  const f = log ? Math.log10 : (v: number) => v;
  const [d0, d1] = [f(domain[0]), f(domain[1])];
  if (!Number.isFinite(d0) || !Number.isFinite(d1) || d0 === d1) throw new Error(`bad domain ${domain}`);
  return (v) => range[0] + ((f(log ? Math.max(v, domain[0]) : v) - d0) / (d1 - d0)) * (range[1] - range[0]);
}

/** SVG path through the points, skipping non-finite values. */
export function linePath(xs: number[], ys: number[], sx: (v: number) => number, sy: (v: number) => number): string {
  const parts: string[] = [];
  let pen = "M";
  for (let i = 0; i < xs.length; i++) {
    const [x, y] = [sx(xs[i]), sy(ys[i])];
    if (!Number.isFinite(x) || !Number.isFinite(y)) continue;
    parts.push(`${pen}${x.toFixed(1)},${y.toFixed(1)}`);
    pen = "L";
  }
  return parts.join(" ");
}

/** Human-readable loss: 1.2e-6 style below 0.001, three decimals otherwise. */
export function formatLoss(v: number): string {
  return Math.abs(v) < 1e-3 ? v.toExponential(1) : v.toFixed(3);
}

/** Check the data file before drawing so a stale export fails loudly rather than drawing nonsense. */
export function validate(data: ExplorerData): string[] {
  const problems: string[] = [];
  const nFreq = Math.floor(data.p / 2);
  if (data.snapshots.length === 0) problems.push("no snapshots");
  data.snapshots.forEach((s, i) => {
    if (s.spectrum.length !== nFreq) problems.push(`snapshot ${i}: expected ${nFreq} frequencies, got ${s.spectrum.length}`);
    const total = s.spectrum.reduce((a, b) => a + b, 0);
    if (Math.abs(total - 1) > 1e-2) problems.push(`snapshot ${i}: spectrum sums to ${total.toFixed(3)}`);
    if (i > 0 && s.epoch <= data.snapshots[i - 1].epoch) problems.push(`snapshot ${i}: epochs not increasing`);
  });
  const h = data.history;
  if (new Set([h.epoch.length, h.train_loss.length, h.test_loss.length, h.train_acc.length, h.test_acc.length]).size !== 1) {
    problems.push("history arrays have different lengths");
  }
  if (data.neurons.best_frequency.length !== data.neurons.best_share.length) problems.push("neuron arrays differ in length");
  return problems;
}
