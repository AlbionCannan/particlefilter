// gen_dataset.js: builds the labelled training data for the trust model.
// Runs randomized simulated drives and records, for every sensor reading the
// filter used, the model's input features plus the TRUE answer the simulator
// knows: was this reading junk / blocked by a game object (1) or a genuine wall
// reading (0)?
//   node ml/gen_dataset.js <out.csv> <firstSeed> <count> [policy]
// policy "hand" (default) runs the hand-written rules while collecting;
// "learned" runs the current trained model (used for a second training round).
"use strict";
const fs = require("fs");
const S = require("./scenarios.js");
const [out = "data.csv", first = "1000", count = "200", policy = "hand"] = process.argv.slice(2);
const overrides = policy === "learned" ? { useLearnedTrust: true } : {};
const cols = ["z", "absRes", "inRange", "wallDist", "streak", "jump", "others", "moved", "shortAbs", "shortStreak"];
const lines = [["scenario", ...cols, "label"].join(",")];
let pos = 0, n = 0;
for (let seed = +first; seed < +first + +count; seed++) {
  const scn = S.makeScenario("train", seed);
  S.runScenario(scn, overrides, (row) => {
    lines.push([seed, ...row.x.map(v => +v.toFixed(6)), row.label].join(","));
    pos += row.label; n++;
  });
}
fs.mkdirSync(require("path").dirname(out), { recursive: true });
fs.writeFileSync(out, lines.join("\n") + "\n");
console.log(`wrote ${out}: ${n} readings from ${count} drives (${policy} policy), ${(100 * pos / n).toFixed(1)}% junk/blocked`);
