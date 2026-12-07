import assert from "node:assert/strict";
import { test } from "node:test";
import { circuitVisibleAt, dominantFrequencies, formatLoss, gini, linePath, nearestSnapshot, neuronsPerFrequency, phaseAt, scale, validate } from "../src/analysis.js";
import type { ExplorerData, Snapshot } from "../src/types.js";

function snap(epoch: number, spectrum: number[], clock = 0): Snapshot {
  return { epoch, spectrum, train_loss: 1, test_loss: 1, restricted_loss: 1, excluded_loss: 1, train_acc: 0, test_acc: 0,
           key_share: 0, clock_explained: clock, weight_norm: 1 };
}

function data(overrides: Partial<ExplorerData> = {}): ExplorerData {
  return {
    p: 7, operation: "add", train_fraction: 0.5, memorise_epoch: 100, grok_epoch: 900, key_frequencies: [2],
    history: { epoch: [0, 50], train_loss: [2, 1], test_loss: [2, 3], train_acc: [0, 1], test_acc: [0, 0] },
    snapshots: [snap(0, [0.3, 0.4, 0.3], 0.1), snap(400, [0.1, 0.8, 0.1], 0.6), snap(900, [0, 1, 0], 0.99)],
    neurons: { best_frequency: [2, 2, 1], best_share: [0.9, 0.95, 0.5] },
    ...overrides,
  };
}

test("nearestSnapshot picks the closest epoch and prefers the earlier on ties", () => {
  const s = data().snapshots;
  assert.equal(nearestSnapshot(s, -5), 0);
  assert.equal(nearestSnapshot(s, 390), 1);
  assert.equal(nearestSnapshot(s, 200), 0);
  assert.equal(nearestSnapshot(s, 5000), 2);
  assert.throws(() => nearestSnapshot([], 0), /no snapshots/);
});

test("phaseAt follows memorisation, circuit formation, cleanup, generalised", () => {
  const d = data();
  assert.equal(phaseAt(d, 0), "memorisation");
  assert.equal(phaseAt(d, 100), "circuit formation");
  assert.equal(phaseAt(d, 699), "circuit formation");
  assert.equal(phaseAt(d, 700), "cleanup");
  assert.equal(phaseAt(d, 900), "generalised");
  assert.equal(phaseAt({ memorise_epoch: 100, grok_epoch: null }, 5000), "circuit formation");
  assert.equal(phaseAt({ memorise_epoch: null, grok_epoch: null }, 5000), "memorisation");
});

test("gini is 0 for equal shares and approaches 1 for a single spike", () => {
  assert.ok(Math.abs(gini([1, 1, 1, 1])) < 1e-12);
  assert.ok(Math.abs(gini([0, 0, 0, 1]) - 0.75) < 1e-12);
  assert.ok(gini(Array.from({ length: 100 }, (_, i) => (i === 0 ? 1 : 0))) > 0.98);
  assert.equal(gini([]), 0);
  assert.equal(gini([0, 0]), 0);
});

test("dominantFrequencies are 1-based and sorted by share", () => {
  assert.deepEqual(dominantFrequencies([0.02, 0.5, 0.04, 0.3, 0.14]), [2, 4, 5]);
  assert.deepEqual(dominantFrequencies([0.01, 0.02]), []);
});

test("neuronsPerFrequency counts only clean neurons", () => {
  const counts = neuronsPerFrequency([4, 4, 9, 9, 9, 2], [0.9, 0.5, 0.99, 0.86, 0.85, 0.1]);
  assert.deepEqual([...counts.entries()], [[4, 1], [9, 3]]);
});

test("circuitVisibleAt finds the first snapshot above the level", () => {
  assert.equal(circuitVisibleAt(data().snapshots)?.epoch, 400);
  assert.equal(circuitVisibleAt(data().snapshots, 0.999), null);
});

test("scale maps linearly and logarithmically", () => {
  const lin = scale([0, 10], [100, 200]);
  assert.equal(lin(0), 100);
  assert.equal(lin(5), 150);
  const log = scale([1e-6, 1], [0, 60], true);
  assert.ok(Math.abs(log(1e-3) - 30) < 1e-9);
  assert.equal(log(0), 0);                       // clamped to the bottom of the domain instead of -Infinity
  assert.throws(() => scale([1, 1], [0, 1]), /bad domain/);
  assert.throws(() => scale([0, 1], [0, 1], true), /bad domain/);
});

test("linePath skips non-finite points", () => {
  const id = (v: number) => v;
  assert.equal(linePath([0, 1, 2], [5, NaN, 7], id, id), "M0.0,5.0 L2.0,7.0");
  assert.equal(linePath([], [], id, id), "");
});

test("formatLoss switches to scientific notation for tiny values", () => {
  assert.equal(formatLoss(1.86e-6), "1.9e-6");
  assert.equal(formatLoss(0.4567), "0.457");
});

test("validate accepts good data and names each problem in bad data", () => {
  assert.deepEqual(validate(data()), []);
  const bad = data({ snapshots: [snap(5, [0.5, 0.5]), snap(5, [0.2, 0.2, 0.2])] });
  bad.history.test_acc = [0];
  bad.neurons.best_share = [];
  const problems = validate(bad).join("\n");
  for (const expected of ["expected 3 frequencies, got 2", "spectrum sums to 0.600", "epochs not increasing", "different lengths", "neuron arrays"]) {
    assert.ok(problems.includes(expected), `missing: ${expected}\n${problems}`);
  }
  assert.deepEqual(validate(data({ snapshots: [] })), ["no snapshots"]);
});
