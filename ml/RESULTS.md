# Trust-model evaluation (simulation only)

All numbers below come from running `ml/evaluate.js`. Every drive here is new: none were used for training the model (`gen_dataset.js` seeds 1000+) or for tuning (`tune.js` seeds 2000+). **These are simulated results; the simulator's noise and game objects are modelled, not measured.**

## Same kinds of conditions as training (60 drives × 40 s)

| Configuration | Mean error (in) | 95th pct (in) | 99th pct (in) | Slip recovery median / 90th pct (ms) | Slips not recovered in 3 s | False recoveries per minute | Score (lower is better) |
|---|---|---|---|---|---|---|---|
| hand rules, defaults | 1.75 | 6.51 | 15.46 | 1300 / 2460 | 28.4% | 0.42 | 5.00 |
| hand rules, tuned | 1.08 | 4.18 | 10.10 | 540 / 1850 | 3.7% | 0.38 | 3.17 |
| learned model, defaults | 1.59 | 6.03 | 8.88 | 1210 / 2520 | 24.7% | 0.53 | 4.61 |
| learned model, tuned | 1.16 | 4.51 | 14.33 | 360 / 1230 | 1.4% | 1.27 | 3.42 |

**Paired comparison, learned-tuned vs hand-tuned (same 60 drives):** learned was better on 41/60 drives. Mean score difference 0.163 (negative favours learned), 95% bootstrap CI [-0.784, 1.281].

## Harsher conditions than training (distribution shift) (60 drives × 40 s)

| Configuration | Mean error (in) | 95th pct (in) | 99th pct (in) | Slip recovery median / 90th pct (ms) | Slips not recovered in 3 s | False recoveries per minute | Score (lower is better) |
|---|---|---|---|---|---|---|---|
| hand rules, defaults | 6.55 | 23.89 | 39.92 | 600 / 1980 | 27.4% | 2.25 | 18.49 |
| hand rules, tuned | 5.66 | 26.25 | 37.95 | 410 / 1740 | 17.3% | 5.47 | 18.79 |
| learned model, defaults | 4.49 | 15.49 | 21.63 | 710 / 2210 | 18.5% | 2.92 | 12.23 |
| learned model, tuned | 3.90 | 15.91 | 27.78 | 360 / 1680 | 9.3% | 11.93 | 11.86 |

**Paired comparison, learned-tuned vs hand-tuned (same 60 drives):** learned was better on 36/60 drives. Mean score difference -3.102 (negative favours learned), 95% bootstrap CI [-5.625, -0.750].

## What happened on the way (attempt 1)

The first evaluation (seeds 3000+) used a model trained only on data collected while the hand rules were running, and a tuner that scored error alone. The tuned learned model looked better (mean error 0.96 in vs 1.28 in) but triggered **19.88 false recoveries per minute** (hand rules: 0.35): the tuner had found a loophole, resetting constantly, that keeps error low in simulation but is fragile in reality. Its paired advantage was also not significant (better on 40/60 drives, mean difference -0.495, 95% CI [-1.550, 0.519]).

Changes made before running the final tests, applied to both rule sets: (1) a setting is only eligible if it averages at most 1 false recovery per minute on the tuning drives; (2) a second round of training data was collected with the learned model running, and the model retrained on both rounds, so it trains on the situations it actually faces; (3) the final tests use fresh seeds (5000+, 6000+), because seeds 3000+ had already influenced decisions.

## Reading these results

- In conditions like training, the learned model and the tuned hand rules are statistically indistinguishable; the tuned hand rules are slightly better on average.
- In harsher conditions than either was tuned for, the learned model is clearly better. The tuned hand rules refuse any disagreement larger than their tuned plausibility limit (11.4 in), so larger slips can't be recovered; the learned model weighs evidence instead of using a hard cutoff.
- Trade-off in normal conditions: the learned model recovers from slips faster and more reliably (median 360 ms vs 540 ms; 1.4% vs 3.7% not recovered within 3 s), but its rare worst moments are worse (99th percentile 14.33 in vs 10.10 in).
- Its main weakness is unnecessary recoveries: 1.27 vs 0.38 per minute in normal conditions (above the 1-per-minute limit it met on the tuning drives) and 11.93 vs 5.47 in harsh ones. This is the first thing to improve, for example by adding the false-recovery rate to the training objective.
- Everything here is simulation. The tuned settings partly reflect the simulator's modelled sensor noise, so they and the model should be validated on real robot logs before being relied on.

## Compute cost

The trust model's features and its 10-weight logistic regression run once per sensor reading (about 100 times per second for three sensors), not once per particle. `test/bench_update.cpp` measured the C++ filter update at about 14–16 µs on a laptop for the old filter, the new filter with hand rules, and the new filter with the learned model alike: the differences were within timing noise. (The JavaScript timing in results_test_in.json also includes the simulated world and the two rule sets' different recovery behaviour, so it is not a measure of the model's cost.) The V5 brain is slower than a laptop and has not been measured.
