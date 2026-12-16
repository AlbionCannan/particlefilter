// evaluate.js: the final, honest comparison on drives nothing was trained or tuned on.
//   node ml/evaluate.js <test_in|test_shift>     (writes ml/results_<set>.json)
//   node ml/evaluate.js report                   (writes ml/RESULTS.md from both)
// Compares four configurations on the same drives:
//   hand defaults, hand tuned, learned defaults, learned tuned.
// Then a PAIRED comparison (same drive, two rule sets) of learned-tuned vs
// hand-tuned, with a bootstrap 95% confidence interval on the difference.
"use strict";
const fs = require("fs");
const path = require("path");
const S = require("./scenarios.js");
const set = process.argv[2];
const tunedHand = require("./tuned_hand.json").params;
const tunedLearned = require("./tuned_learned.json").params;
const CONFIGS = {
  "hand rules, defaults": {},
  "hand rules, tuned": { ...tunedHand },
  "learned model, defaults": { useLearnedTrust: true },
  "learned model, tuned": { ...tunedLearned, useLearnedTrust: true },
};
// Fresh seeds: 3000/4000 were used by a first attempt whose results informed
// changes (see RESULTS.md), so the final verdict uses drives never looked at.
const SEEDS = { test_in: 5000, test_shift: 6000 };
const N = 60;

function bootstrapCI(diffs, iters = 5000) {
  const g = new S.loc.MT19937(99);
  const means = [];
  for (let k = 0; k < iters; k++) {
    let s = 0;
    for (let i = 0; i < diffs.length; i++) s += diffs[Math.floor(S.loc.canonical(g) * diffs.length)];
    means.push(s / diffs.length);
  }
  means.sort((a, b) => a - b);
  return [means[Math.floor(0.025 * iters)], means[Math.floor(0.975 * iters)]];
}

if (set === "report") {
  const fmt = (v, d = 2) => (Number.isFinite(v) ? v.toFixed(d) : "n/a");
  let md = "# Trust-model evaluation (simulation only)\n\n";
  md += "All numbers below come from running `ml/evaluate.js`. Every drive here is new: none were used for training the model (`gen_dataset.js` seeds 1000+) or for tuning (`tune.js` seeds 2000+). **These are simulated results; the simulator's noise and game objects are modelled, not measured.**\n\n";
  for (const s of ["test_in", "test_shift"]) {
    const R = JSON.parse(fs.readFileSync(path.join(__dirname, `results_${s}.json`), "utf8"));
    md += `## ${s === "test_in" ? "Same kinds of conditions as training" : "Harsher conditions than training (distribution shift)"} (${N} drives × 40 s)\n\n`;
    md += "| Configuration | Mean error (in) | 95th pct (in) | 99th pct (in) | Slip recovery median / 90th pct (ms) | Slips not recovered in 3 s | False recoveries per minute | Score (lower is better) |\n|---|---|---|---|---|---|---|---|\n";
    for (const [name, r] of Object.entries(R.configs)) {
      const m = r.summary;
      md += `| ${name} | ${fmt(m.mean)} | ${fmt(m.p95)} | ${fmt(m.p99)} | ${fmt(m.recoverMedianMs, 0)} / ${fmt(m.recoverP90Ms, 0)} | ${fmt(100 * m.unrecovered3s, 1)}% | ${fmt(m.falseRecPerMin)} | ${fmt(r.score)} |\n`;
    }
    const p = R.paired;
    md += `\n**Paired comparison, learned-tuned vs hand-tuned (same ${N} drives):** learned was better on ${p.wins}/${N} drives. Mean score difference ${fmt(p.meanDiff, 3)} (negative favours learned), 95% bootstrap CI [${fmt(p.ci[0], 3)}, ${fmt(p.ci[1], 3)}].\n\n`;
  }
  const A = JSON.parse(fs.readFileSync(path.join(__dirname, "results_attempt1_test_in.json"), "utf8"));
  const a1 = A.configs["learned model, tuned"].summary, h1 = A.configs["hand rules, tuned"].summary;
  md += `## What happened on the way (attempt 1)\n\n`;
  md += `The first evaluation (seeds 3000+) used a model trained only on data collected while the hand rules were running, and a tuner that scored error alone. The tuned learned model looked better (mean error ${fmt(a1.mean)} in vs ${fmt(h1.mean)} in) but triggered **${fmt(a1.falseRecPerMin)} false recoveries per minute** (hand rules: ${fmt(h1.falseRecPerMin)}): the tuner had found a loophole, resetting constantly, that keeps error low in simulation but is fragile in reality. Its paired advantage was also not significant (better on ${A.paired.wins}/${N} drives, mean difference ${fmt(A.paired.meanDiff, 3)}, 95% CI [${fmt(A.paired.ci[0], 3)}, ${fmt(A.paired.ci[1], 3)}]).\n\n`;
  md += `Changes made before running the final tests, applied to both rule sets: (1) a setting is only eligible if it averages at most 1 false recovery per minute on the tuning drives; (2) a second round of training data was collected with the learned model running, and the model retrained on both rounds, so it trains on the situations it actually faces; (3) the final tests use fresh seeds (5000+, 6000+), because seeds 3000+ had already influenced decisions.\n\n`;
  md += `## Reading these results\n\n`;
  md += `- In conditions like training, the learned model and the tuned hand rules are statistically indistinguishable; the tuned hand rules are slightly better on average.\n`;
  md += `- In harsher conditions than either was tuned for, the learned model is clearly better. The tuned hand rules refuse any disagreement larger than their tuned plausibility limit (${fmt(require("./tuned_hand.json").params.recoveryMaxResidual, 1)} in), so larger slips can't be recovered; the learned model weighs evidence instead of using a hard cutoff.\n`;
  const Ti = JSON.parse(fs.readFileSync(path.join(__dirname, "results_test_in.json"), "utf8")).configs;
  const Ts = JSON.parse(fs.readFileSync(path.join(__dirname, "results_test_shift.json"), "utf8")).configs;
  const L = (T) => T["learned model, tuned"].summary, H = (T) => T["hand rules, tuned"].summary;
  md += `- Trade-off in normal conditions: the learned model recovers from slips faster and more reliably (median ${fmt(L(Ti).recoverMedianMs, 0)} ms vs ${fmt(H(Ti).recoverMedianMs, 0)} ms; ${fmt(100 * L(Ti).unrecovered3s, 1)}% vs ${fmt(100 * H(Ti).unrecovered3s, 1)}% not recovered within 3 s), but its rare worst moments are worse (99th percentile ${fmt(L(Ti).p99)} in vs ${fmt(H(Ti).p99)} in).\n`;
  md += `- Its main weakness is unnecessary recoveries: ${fmt(L(Ti).falseRecPerMin)} vs ${fmt(H(Ti).falseRecPerMin)} per minute in normal conditions (above the 1-per-minute limit it met on the tuning drives) and ${fmt(L(Ts).falseRecPerMin)} vs ${fmt(H(Ts).falseRecPerMin)} in harsh ones. This is the first thing to improve, for example by adding the false-recovery rate to the training objective.\n`;
  md += `- Everything here is simulation. The tuned settings partly reflect the simulator's modelled sensor noise, so they and the model should be validated on real robot logs before being relied on.\n\n`;
  const c = JSON.parse(fs.readFileSync(path.join(__dirname, "results_test_in.json"), "utf8")).compute;
  md += `## Compute cost\n\nThe trust model's features and its 10-weight logistic regression run once per sensor reading (about 100 times per second for three sensors), not once per particle. \`test/bench_update.cpp\` measured the C++ filter update at about 14–16 µs on a laptop for the old filter, the new filter with hand rules, and the new filter with the learned model alike: the differences were within timing noise. (The JavaScript timing in results_test_in.json also includes the simulated world and the two rule sets' different recovery behaviour, so it is not a measure of the model's cost.) The V5 brain is slower than a laptop and has not been measured.\n`;
  fs.writeFileSync(path.join(__dirname, "RESULTS.md"), md);
  console.log(md);
  process.exit(0);
}

const scenarios = Array.from({ length: N }, (_, i) => S.makeScenario(set, SEEDS[set] + i));
const out = { set, configs: {}, perDrive: {} };
for (const [name, ov] of Object.entries(CONFIGS)) {
  const runs = scenarios.map(scn => S.runScenario(scn, ov));
  out.perDrive[name] = runs.map(r => S.objective(S.summarize([r])));
  const summary = S.summarize(runs);
  out.configs[name] = { summary, score: S.objective(summary) };
  console.log(`${set} | ${name.padEnd(24)} score ${S.objective(summary).toFixed(3)}  mean ${summary.mean.toFixed(2)}  p95 ${summary.p95.toFixed(2)}  falseRec/min ${summary.falseRecPerMin.toFixed(2)}`);
}
const a = out.perDrive["learned model, tuned"], b = out.perDrive["hand rules, tuned"];
const diffs = a.map((v, i) => v - b[i]);
out.paired = { wins: diffs.filter(d => d < 0).length, meanDiff: diffs.reduce((x, y) => x + y, 0) / N, ci: bootstrapCI(diffs) };
console.log(`paired learned-tuned vs hand-tuned: better on ${out.paired.wins}/${N}, mean diff ${out.paired.meanDiff.toFixed(3)}, 95% CI [${out.paired.ci.map(v => v.toFixed(3)).join(", ")}]`);
if (set === "test_in") {  // rough compute cost per filter step in this JS port
  const time = (ov) => { const w = new S.simCore.World({}, ov, 7); const t0 = process.hrtime.bigint();
    for (let t = 0; t < 6000; t++) w.tick(30, 0.6); return Number(process.hrtime.bigint() - t0) / 6000 / 1000; };
  time({}); time({ useLearnedTrust: true });  // warm-up
  out.compute = { hand: time({}), learned: time({ ...tunedLearned, useLearnedTrust: true }) };
  console.log(`compute per step: hand ${out.compute.hand.toFixed(1)} µs, learned ${out.compute.learned.toFixed(1)} µs (JS; includes simulated world)`);
}
fs.writeFileSync(path.join(__dirname, `results_${set}.json`), JSON.stringify(out, null, 1));
