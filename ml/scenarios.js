// scenarios.js: randomized simulated drives, shared by the dataset generator,
// the tuner and the evaluator, so all three see exactly the same kinds of runs.
"use strict";
const path = require("path");
const loc = require(path.join(__dirname, "../sim/mcl_port.js"));
global.loc = loc;
const simCore = require(path.join(__dirname, "../sim/sim_core.js"));

// Each profile describes a distribution of conditions. "train" and "test_in"
// share a distribution (different random seeds); "test_shift" is deliberately
// harsher, to check the model still works on conditions it never trained on.
const PROFILES = {
  train:      { objects: [0, 8],   junk: [0.0, 0.12],  noise: [0.005, 0.02], wheel: [0.0, 0.04],  slipMag: [3, 10],  slipEvery: [6, 12], route: "random" },
  test_in:    { objects: [0, 8],   junk: [0.0, 0.12],  noise: [0.005, 0.02], wheel: [0.0, 0.04],  slipMag: [3, 10],  slipEvery: [6, 12], route: "random" },
  test_shift: { objects: [8, 12],  junk: [0.15, 0.20], noise: [0.02, 0.03],  wheel: [0.05, 0.06], slipMag: [10, 14], slipEvery: [4, 8],  route: "square" },
};
const SQUARE = [{ x: 36, y: -36 }, { x: 36, y: 36 }, { x: -36, y: 36 }, { x: -36, y: -36 }];

function makeScenario(profileName, seed, seconds = 40) {
  const P = PROFILES[profileName];
  const g = new loc.MT19937(seed * 7919 + 17);
  const u = () => loc.canonical(g);
  const range = ([a, b]) => a + (b - a) * u();
  const nObj = Math.floor(range([P.objects[0], P.objects[1] + 1 - 1e-9]));
  const objects = [];
  for (let k = 0; k < nObj; k++) objects.push({ x: (u() * 2 - 1) * 62, y: (u() * 2 - 1) * 62 });
  const route = P.route === "square" ? SQUARE.slice()
    : Array.from({ length: 6 }, () => ({ x: (u() * 2 - 1) * 48, y: (u() * 2 - 1) * 48 }));
  const slips = [];
  for (let t = range(P.slipEvery); t < seconds - 2; t += range(P.slipEvery)) {
    const a = u() * 2 * Math.PI, m = range(P.slipMag);
    slips.push({ tick: Math.round(t * 100), dx: m * Math.cos(a), dy: m * Math.sin(a) });
  }
  return {
    profile: profileName, seed, ticks: seconds * 100, objects, route, slips,
    world: { garbageProb: range(P.junk), sensorNoiseFrac: range(P.noise), wheelScaleError: range(P.wheel) * (u() < 0.5 ? -1 : 1) },
  };
}

// Runs one scenario. mclOverrides switch rule sets / tuning. onUpdate(row) is
// called for every valid reading the filter used, with its features and label.
function runScenario(scn, mclOverrides = {}, onUpdate = null) {
  const w = new simCore.World(scn.world, mclOverrides, scn.seed);
  w.objects = scn.objects;
  const L = w.localizer;
  let wp = 0, lastUpdates = 0, lastRec = 0;
  const errs = [], recoveries = [], slipTicks = scn.slips.map(s => s.tick);
  const recoverTimes = [];
  let pendingSlip = null, si = 0;
  for (let t = 0; t < scn.ticks; t++) {
    const cmd = simCore.autopilot(L.getPose(), scn.route[wp]);
    if (cmd.dist < 3) wp = (wp + 1) % scn.route.length;
    w.tick(cmd.v, cmd.w);
    if (si < scn.slips.length && scn.slips[si].tick === t) {
      w.slip(scn.slips[si].dx, scn.slips[si].dy);
      pendingSlip = { tick: t }; si++;
    }
    if (onUpdate && L.stats.updates !== lastUpdates) {
      for (const f of L.mcl.lastFeatures) {
        const wi = w.sensorMap[f.idx], r = w.rays[wi];
        onUpdate({ x: f.x, junkProb: f.junkProb, label: (r.garbage || r.blocked) ? 1 : 0, sensor: wi, tick: t });
      }
    }
    lastUpdates = L.stats.updates;
    if (L.stats.recoveries !== lastRec) { recoveries.push(t); lastRec = L.stats.recoveries; }
    const e = w.errors().mcl;
    if (t >= 300) errs.push(e);
    if (pendingSlip && t > pendingSlip.tick) {
      if (e < 2.0) { recoverTimes.push((t - pendingSlip.tick) * 10); pendingSlip = null; }
      else if (t - pendingSlip.tick >= 300) { recoverTimes.push(Infinity); pendingSlip = null; }
    }
  }
  // A recovery counts as false if no slip happened in the 1.5 s before it.
  const falseRec = recoveries.filter(rt => !slipTicks.some(st => rt >= st && rt - st <= 150)).length;
  return { errs, recoverTimes, falseRec, slips: scn.slips.length };
}

// Aggregates many runs into the numbers we compare configurations on.
function summarize(results) {
  const all = results.flatMap(r => r.errs).sort((a, b) => a - b);
  const q = (p) => all[Math.min(all.length - 1, Math.floor(p * all.length))];
  const rt = results.flatMap(r => r.recoverTimes);
  const finite = rt.filter(Number.isFinite).sort((a, b) => a - b);
  return {
    mean: all.reduce((a, b) => a + b, 0) / all.length,
    p95: q(0.95), p99: q(0.99), max: all[all.length - 1],
    recoverMedianMs: finite.length ? finite[Math.floor(finite.length / 2)] : NaN,
    recoverP90Ms: finite.length ? finite[Math.floor(finite.length * 0.9)] : NaN,
    unrecovered3s: rt.length ? (rt.length - finite.length) / rt.length : 0,
    falseRecPerMin: results.reduce((a, r) => a + r.falseRec, 0) / (results.length * (results[0].errs.length + 300) / 6000),
  };
}
// The single number the tuner minimizes (same for both rule sets, so it's fair).
const objective = (s) => s.mean + 0.5 * s.p95;

module.exports = { PROFILES, makeScenario, runScenario, summarize, objective, loc, simCore };
