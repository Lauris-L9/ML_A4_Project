# Step 3 – entries to add to /ai_governance

## AI_AUDIT.md

### S3-1 Unsourced literature claim (Step 2 synthesis)
- **AI output:** "gradient-boosted trees and neural networks typically achieve R² ∈ [0.70, 0.90] when physical picker-routing distances are recorded".
- **Problem:** no reference given; we could not find a paper supporting this range. Presenting it as state of the art is a fabricated benchmark.
- **Fix:** sentence removed from the report, correction stated in Step 3, section 3.1. Benchmarks are now limited to the papers we actually read (Grinsztajn et al. 2022, Shwartz-Ziv & Armon 2022).

### S3-2 Biased "noise" reference for mutual information
- **AI output:** compare the MI of each feature with the max MI of 20 Gaussian noise columns.
- **Problem:** on our data `reorder_point` (integer, 90 values) had MI = 0.030 vs 0.017 for noise, which suggested a signal. The kNN MI estimator is biased upwards for discrete features with many ties, so continuous Gaussian columns are not a valid null.
- **Fix:** null distribution built by permuting y for each feature (50 permutations, then 500 for the top feature) + Bonferroni correction for 16 tests. Result: p = 0.030 > 0.0031, not significant; MI also varies 0.026–0.032 with the estimator seed.

### S3-3 Unconstrained stacking meta-model
- **AI output:** `StackingRegressor(final_estimator=RidgeCV(...))`.
- **Problem:** in a test run (synthetic copy of the schema), the meta-model gave negative weights (e.g. −0.57 on RF). Negative weights between correlated base models only fit noise and have no interpretation.
- **Fix:** `LinearRegression(positive=True)` (non-negative stacking, Breiman 1996). On the real data all five weights are 0 and only the intercept (95.2 s) remains.

### S3-4 Model selection on the test set in the error analysis
- **AI output:** residual analysis run on `test_table.drop("Dummy_mean").index[0]`, i.e. the model with the best *test* MAE.
- **Problem:** choosing the analysed model from test scores is a form of selection on the hold-out set.
- **Fix:** the model is now chosen from the nested-CV ranking (`best_name`) before looking at the test set.

### S3-5 Misleading output and wrong reading of a plot
- **AI output (a):** the permutation-test cell printed "Model tested: <best CV model>" but actually tested a fixed HistGradientBoosting.
- **AI output (b):** draft conclusion said the learning curve was "flat".
- **Problem:** (a) the printed name did not match the model tested; (b) the numbers show validation MAE going from 44.58 s to 43.40 s and train MAE from 32.80 s to 40.01 s: not flat, the model converges towards the mean predictor.
- **Fix:** (a) print removed, comment states the model; (b) learning-curve values are now printed and the conclusion was rewritten from them.

### S3-6 Zero-variance case in the corrected t-test
- **AI output:** `corrected_ttest` returned NaN when the fold differences were all 0.
- **Problem:** ElasticNet with α = 10 sets every coefficient to 0 and is exactly the Dummy; the table showed `p = NaN`, which reads like a bug.
- **Fix:** zero variance now returns t = 0, p = 1, with a comment explaining why.

## PROMPT_LOG.md

### P-S3 Step 3 implementation (Claude)
- **Prompt (verbatim):** "réalise le step3 stp" + uploaded notebook, Week 1 report, project guidelines and governance brief, then the dataset.
- **Context given to the model:** guidelines Step 3 checklist (limitations, advanced algorithms, learning/testing plan, ensembles, out-of-course algorithm with a reference paper, comparison with baseline); existing split (80/20, `random_state=42`) and 5-fold CV from Step 2.
- **Constraints we checked in the output:** same split and folds as Step 2; preprocessing inside the `Pipeline`; nested CV for tuned models; early-stopping set taken from the training part of each fold (never from the validation fold); test set used once; every reference checked on the publisher's page (AAAI, NeurIPS, Elsevier).
- **What we changed after review:** see AI_AUDIT S3-2 to S3-6.
- **Note:** our first prompt for this step was bare; the constraints above were imposed while auditing, not written in the prompt. For Step 4 we will write them into the prompt directly.
