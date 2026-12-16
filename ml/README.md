# ML: a learned "trust this reading?" model for the particle filter

The particle filter has to decide, for every distance-sensor reading, whether it
reflects the wall or is junk / blocked by a game object, and whether a run of
disagreements means the robot's pose is actually wrong. That used to be done
with hand-written rules and hand-picked thresholds. This folder trains a small
logistic-regression model to make that call instead, and evaluates it fairly
against the hand rules. **Everything here is simulation**; see RESULTS.md.

## How the model is used (in `include/localization/mcl.hpp`)

For each valid reading, `MCL::trustFeatures()` computes 10 numbers from the
filter's own state (how far the reading disagrees with the estimate and in
which direction, how long it has disagreed, how much it jumped, whether the
other sensors disagree, how far the robot moved...). `trust::junkProbability()`
turns them into the probability the reading is junk. With
`MCLConfig::useLearnedTrust = true` that probability:

1. replaces the fixed `outlierProb` in that reading's sensor model, and
2. replaces the long/short streak rules: recovery happens after
   `learnedRecoveryCount` disagreements in a row that the model believes.

With `useLearnedTrust = false` (the default) the filter behaves exactly as
before; this was verified byte-for-byte.

## Files

| File | What it is for |
|---|---|
| `scenarios.js` | Randomized simulated drives (objects, junk, noise, wheel error, slips) and the metrics. Shared by everything below so all scripts see the same kinds of runs. |
| `gen_dataset.js` | Builds labelled training data: features of every reading plus the true label the simulator knows (junk/blocked or genuine). |
| `train.py` | Fits the logistic regression (Newton's method in NumPy), reports validation metrics on held-out drives, compares against a trivial baseline and optional reference models, and writes the model to `trust_model.json`, `include/localization/trust_model.hpp` and `sim/trust_model.js`. |
| `tune.js` | Fair tuning: random search with the same budget and drives for both rule sets, limited to settings with at most 1 false recovery per minute. |
| `export_presets.js` | Turns the tuned settings into `include/localization/mcl_presets.hpp` and `sim/presets.js`, so the C++ and the simulator use identical numbers. |
| `evaluate.js` | Final comparison on fresh drives, including paired statistics, and writes `RESULTS.md`. |
| `RESULTS.md` | The results, including a first attempt that exposed a problem and what was changed. |
| `trust_model.json` | The trained model, its validation metrics and calibration. |
| `tuned_*.json`, `tuning_*.json` | Best settings and every tuning trial. |
| `results_*.json` | Raw evaluation numbers. `*_attempt1*` and `trust_model_round1.json` are kept as a record of the first attempt. |
| `data/` | Generated training data (not committed; regenerate with the commands below). |

## Reproduce from scratch (run from the project root)

Needs Node, and Python 3 with NumPy for training (`pip3 install numpy`;
scikit-learn is optional, only for the reference models).

```bash
node ml/gen_dataset.js ml/data/round1.csv 1000 200 hand      # ~35 s
python3 ml/train.py ml/data/round1.csv                        # model v1
node ml/gen_dataset.js ml/data/round2.csv 1200 200 learned   # data with model v1 in the loop
python3 ml/train.py ml/data/round1.csv ml/data/round2.csv     # final model
rm -f ml/tuning_hand.json ml/tuning_learned.json
node ml/tune.js hand 0 29 && node ml/tune.js learned 0 29     # ~11 min in total
node ml/export_presets.js
node ml/evaluate.js test_in && node ml/evaluate.js test_shift # ~4 min
node ml/evaluate.js report                                    # writes ml/RESULTS.md
python3 sim/build.py                                          # rebuild the simulator page
```

After retraining, rerun the checks: `g++ -std=c++20 -O2 -I include test/mcl_sim.cpp -o /tmp/mcl_sim && /tmp/mcl_sim`,
and the parity check in both modes (`./parity_trace <seed> learned`).
