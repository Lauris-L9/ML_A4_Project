# AI_AUDIT.md – Catch & Correct report

Each entry: what the AI produced, why it was wrong, how we fixed it and where.
Requirement: at least 4 entries, at least 1 per student.


Author: Lauris

Where: Step 3, cell 3.3 (ensembles) and cell 3.6 bis (permutation test and learning curve), code generated in P-S3.

Flaw in the AI output: the generated code fixed the hyperparameters of the base learners of StackingRegressor / VotingRegressor and of the HGB used in 3.6 bis "at regularised values", picked after reading the 3.2 nested-CV results. Those results come from the same 5 outer folds that are then used to score the ensembles. The model selection has seen the validation folds, so the ensemble scores are not nested. The AI's own comment presented this as a neutral choice and did not mention the bias.
Root cause: the prompt did not ask for every tuned or hand-picked setting to be chosen inside an inner CV. The model applied nested CV to the 3.2 models but not to the settings it chose by hand afterwards.
How it was caught: constrained review P-S3-R (checklist: same folds and same metric for every model, test set used once, no leakage). I traced where each fixed value came from in the code and confirmed it was read from the 3.2 output.
Fix: we kept the fixed settings (re-nesting the ensembles would cost about 5x the compute for a result already at the Dummy level) and stated the limit in 3.9: these CV scores are slightly optimistic. The bias favours the ensembles, and they still do not beat the Dummy (Stacking 43.12 s vs 43.11 s, corrected p = 0.52), so the conclusion holds.
Same review, related fix: the comparison table used ddof=0 for the fold std while the corrected t-test uses ddof=1. All fold std now use ddof=1.
Verification: notebook rerun from scratch (Restart & Run All). The Dummy still gives 43.11 s and no model beats it in the 3.6 table.
Notebook review
NB-1 Goodness-of-fit test with parameters estimated from the same data, and a wrong leakage criterion



Author: Maxime


Where: answer to prompt P-NB, section 3 (« Rigueur méthodologique »).

Flaw 1 – violated test assumption. The AI proposed kstest(y, uniform(loc=y.min(), scale=y.max()-y.min()).cdf) to test whether the target is uniform. The Kolmogorov-Smirnov p-value is only valid when the reference distribution is fully specified before seeing the data. Here both bounds are estimated from y itself, which pulls the fitted distribution towards the sample and makes the test too lenient: the p-value is biased upwards, so "p > 0.05, uniformity not rejected" is the answer the test is built to give. The KS test also assumes a continuous distribution, while the target takes integer values in seconds (ties). It was also run on the full y, test rows included.
Flaw 2 – wrong leakage criterion. For KPI_score, the AI wrote that if the R² "jumps" when the variable is added, "c'est du leakage avéré". A large gain only shows the variable is predictive. Leakage is about whether the value would be known at prediction time, or is computed from the target. A legitimate strong feature would be wrongly removed, and a leaking feature with a small gain would be kept.
Root cause: the prompt did not name the test to use nor ask for its assumptions to be listed. The model chose the most common goodness-of-fit test without checking its conditions, and reduced leakage to a score test.
Fix:
KS not used. The uniformity check stays the χ² test on fixed 10-second bins computed on the training set only (section 3.1). 
KPI_score stays removed, with the right justification: it is a composite performance indicator computed after the operation, so it would not be available when predicting picking time. It is not removed because of its effect on R².


## Step 3

### S3-1 Unsourced literature claim (Step 2 synthesis)
- **Author:** Maël
- **AI output:** "gradient-boosted trees and neural networks typically achieve R² ∈ [0.70, 0.90] when physical picker-routing distances are recorded".
- **Problem:** no reference given; we could not find a paper supporting this range. Presenting it as state of the art is a fabricated benchmark.
- **Fix:** sentence removed from the report, correction stated in Step 3, section 3.1. Benchmarks are now limited to the papers we actually read (Grinsztajn et al. 2022, Shwartz-Ziv & Armon 2022).

### S3-2 Biased "noise" reference for mutual information
- **Author:** Maël
- **AI output:** compare the MI of each feature with the max MI of 20 Gaussian noise columns.
- **Problem:** on our data `reorder_point` (integer, 90 values) had MI = 0.030 vs 0.017 for noise, which suggested a signal. The kNN MI estimator is biased upwards for discrete features with many ties, so continuous Gaussian columns are not a valid null.
- **Fix:** null distribution built by permuting y for each feature (50 permutations, then 500 for the top feature) + Bonferroni correction for 16 tests. Result: p = 0.030 > 0.0031, not significant; MI also varies 0.026–0.032 with the estimator seed.

### S3-3 Unconstrained stacking meta-model
- **Author:** Maël
- **AI output:** `StackingRegressor(final_estimator=RidgeCV(...))`.
- **Problem:** in a test run (synthetic copy of the schema), the meta-model gave negative weights (e.g. −0.57 on RF). Negative weights between correlated base models only fit noise and have no interpretation.
- **Fix:** `LinearRegression(positive=True)` (non-negative stacking, Breiman 1996). On the real data all five weights are 0 and only the intercept (95.2 s) remains.

### S3-4 Model selection on the test set in the error analysis
- **Author:** Maël
- **AI output:** residual analysis run on `test_table.drop("Dummy_mean").index[0]`, i.e. the model with the best *test* MAE.
- **Problem:** choosing the analysed model from test scores is a form of selection on the hold-out set.
- **Fix:** the model is now chosen from the nested-CV ranking (`best_name`) before looking at the test set.

### S3-5 Misleading output and wrong reading of a plot
- **Author:** Maël
- **AI output (a):** the permutation-test cell printed "Model tested: <best CV model>" but actually tested a fixed HistGradientBoosting.
- **AI output (b):** draft conclusion said the learning curve was "flat".
- **Problem:** (a) the printed name did not match the model tested; (b) the numbers show validation MAE going from 44.58 s to 43.40 s and train MAE from 32.80 s to 40.01 s: not flat, the model converges towards the mean predictor.
- **Fix:** (a) print removed, comment states the model; (b) learning-curve values are now printed and the conclusion was rewritten from them.

### S3-6 Zero-variance case in the corrected t-test
- **Author:** Maël
- **AI output:** `corrected_ttest` returned NaN when the fold differences were all 0.
- **Problem:** ElasticNet with α = 10 sets every coefficient to 0 and is exactly the Dummy; the table showed `p = NaN`, which reads like a bug.
- **Fix:** zero variance now returns t = 0, p = 1, with a comment explaining why.
