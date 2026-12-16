// tune.js: fair tuning for BOTH rule sets, with the same budget and the same drives.
// Random search over each rule set's settings; trial 0 is always the current
// defaults, so tuning can never make things worse than before.
//   node ml/tune.js <hand|learned> <firstTrial> <lastTrial>   (resumable; appends)
// Results go to ml/tuning_<mode>.json; the best settings to ml/tuned_<mode>.json.
"use strict";
const fs = require("fs");
const path = require("path");
const S = require("./scenarios.js");
const [mode, first, last] = [process.argv[2], +process.argv[3], +process.argv[4]];
if (!["hand", "learned"].includes(mode)) throw new Error("mode must be hand or learned");
const TUNE_SEEDS = Array.from({ length: 24 }, (_, i) => 2000 + i);  // never used for training or testing
const SPACES = {
  hand: { sensorSigmaFrac: [0.02, 0.10], outlierProb: [0.03, 0.30], recoveryMaxResidual: [6, 30],
          recoveryCount: [2, 8, "int"], recoveryCountShort: [3, 14, "int"], recoverySpread: [4, 14] },
  learned: { sensorSigmaFrac: [0.02, 0.10], trustMin: [0.005, 0.10], learnedGenuineBelow: [0.05, 0.7],
             learnedRecoveryCount: [1, 6, "int"], recoverySpread: [4, 14] },
};
const file = path.join(__dirname, `tuning_${mode}.json`);
const log = fs.existsSync(file) ? JSON.parse(fs.readFileSync(file, "utf8")) : [];
const scenarios = TUNE_SEEDS.map(s => S.makeScenario("train", s));
for (let trial = first; trial <= last; trial++) {
  if (log.some(e => e.trial === trial)) continue;
  const g = new S.loc.MT19937(trial * 101 + (mode === "hand" ? 1 : 2));
  const params = {};
  if (trial > 0) for (const [k, [a, b, type]] of Object.entries(SPACES[mode])) {
    const v = a + (b - a + (type === "int" ? 1 - 1e-9 : 0)) * S.loc.canonical(g);
    params[k] = type === "int" ? Math.floor(v) : +v.toFixed(4);
  }
  const overrides = { ...params, useLearnedTrust: mode === "learned" };
  const summary = S.summarize(scenarios.map(scn => S.runScenario(scn, overrides)));
  log.push({ trial, params, summary, score: S.objective(summary) });
  fs.writeFileSync(file, JSON.stringify(log, null, 1));
  console.log(`${mode} trial ${trial}: score ${S.objective(summary).toFixed(3)} (mean ${summary.mean.toFixed(2)}, p95 ${summary.p95.toFixed(2)}) ${JSON.stringify(params)}`);
}
// Only settings that keep recovery a rare emergency action are eligible:
// at most 1 false recovery per minute on average (applies to both rule sets).
const MAX_FALSE_REC_PER_MIN = 1.0;
const eligible = log.filter(e => e.summary.falseRecPerMin <= MAX_FALSE_REC_PER_MIN);
const best = (eligible.length ? eligible : log).reduce((a, b) => (b.score < a.score ? b : a));
fs.writeFileSync(path.join(__dirname, `tuned_${mode}.json`), JSON.stringify(best, null, 1));
console.log(`best eligible so far: trial ${best.trial}, score ${best.score.toFixed(3)}, false recoveries/min ${best.summary.falseRecPerMin.toFixed(2)} (${eligible.length}/${log.length} trials eligible)`);
