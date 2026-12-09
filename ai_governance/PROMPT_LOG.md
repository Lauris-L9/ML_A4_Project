# PROMPT_LOG.md – High-stakes prompts


Step 3
S3-7 Ensemble settings chosen on the evaluation folds (non-nested selection)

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

