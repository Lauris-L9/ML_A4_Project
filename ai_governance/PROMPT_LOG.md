# PROMPT_LOG.md – High-stakes prompts


Step 3
S3-7 Ensemble settings chosen on the evaluation folds (non-nested selection)


P-S3-R Review of model training and comparison (Claude)

Author: Lauris

Prompt (verbatim): full notebook ML_Project.ipynb (with outputs) sent for review against this checklist, written before the review: « Vérifie la partie entraînement/comparaison : mêmes folds et même métrique pour tous les modèles, test set utilisé une seule fois, pas de fuite dans le preprocessing, résultats en moyenne ± écart-type. Signale tout ce qui ne respecte pas ça. »
Context given to the model: Step 2 baselines, Step 3 versions v0.2 to v0.4, comparison table (3.6), hold-out test (3.7); then the project guidelines and governance brief.

Constraints we checked in the output:
every model is scored on the same 80/20 split and the same 5 outer folds. Fallback test: the Dummy reproduces the Step 2 score exactly (43.11 s);
X_test is only used in 3.7 (final evaluation) and 3.8 (error analysis of the model already selected on CV), never for a choice;
preprocessing inside the Pipeline; early stopping on an inner split of the training fold; stacking meta-model trained on out-of-fold predictions;
fold standard deviations computed the same way everywhere.
What we changed after review:
the Kruskal-Wallis tests on zone and category were run on the full dataset, test rows included. They now run on the training set only, after the split (Step 2 cells), and the conclusion text no longer quotes the old p-values;
the settings of the ensembles (3.3) and of the HGB used for the permutation test and the learning curve (3.6 bis) were fixed after seeing the 3.2 results on the same folds, so their scores are not nested. We kept them and added this limit to 3.9: the bias favours these models and none of them beats the Dummy;
fold std was computed with ddof=0 in the tables but ddof=1 in the corrected t-test. All fold std now use ddof=1; numbers in 3.1 and 3.9 updated (≈ 1.1 → 1.2 s, TabNet 1.36 → 1.52 s).
Note: unlike P-S3, the constraints were written in the prompt before the review. The model found the three issues; we checked each one in the code before changing it.




Notebook review
P-NB Notebook clean-up and methodological review (Gemini)

Author: Maxime

Prompt (verbatim): « Tu es un data scientist senior qui relit un notebook de projet de Master en machine learning (régression). Je te joins mon notebook ML_Project.ipynb. Objectif : prédire picking_time_seconds sur un dataset logistique (3204 lignes, 23 colonnes). Le notebook servira aussi de support à une présentation orale de groupe, donc il doit être propre, structuré et défendable devant un jury. Ce que je te demande, dans cet ordre : 1. NETTOYAGE DE LA STRUCTURE […] 2. CORRECTION DE LA SYNTHÈSE MARKDOWN […] 3. RIGUEUR MÉTHODOLOGIQUE […] 4. MODÈLES ET ÉVALUATION […] »
Context given to the model: full notebook with outputs; task type (regression), target, dataset size; the notebook is also the support for the oral defense.
Constraints we checked in the output:
the answer ran nothing: every result is given as "attendu" (expected). We treated each of them as a hypothesis to test, not as a result;
every statistical test proposed was checked against its assumptions before use (see AI_AUDIT, Maxime's entry);
every leakage claim was checked against the code: where the statistic is computed (train or full data) and whether the variable would be available at prediction time;
any number or reference it removed or added in the markdown was checked against the notebook outputs.
What we changed after review: 
Note: the prompt fixes a role, a goal and an order of tasks, but leaves the leakage boundaries and the assumptions to check implicit under "rigueur méthodologique". The answer shows the cost: it proposes a test whose assumptions are not met and a leakage criterion that does not test leakage. A better prompt would have listed them.



Author: Maël

Prompt (verbatim): « réalise le step3 stp »

Context given to the model: Step 2 notebook with outputs, Week 1 report, project guidelines and governance brief; the dataset was added in a follow-up message. The guidelines carried the Step 3 checklist (limitations of v0.1, advanced course algorithms, learning/testing plan, ensembles, one out-of-syllabus model with a reference paper, comparison with the baseline).

Constraints we checked in the output:
same split (80/20, random_state=42) and same 5 folds as Step 2;
preprocessing inside the Pipeline, refit on each training fold;
nested CV for every tuned model (inner 3 folds to tune, outer 5 folds to score);
TabNet early-stopping set taken from the training part of each fold, never from the validation fold;
test set used once, model chosen on CV only;
every number in the conclusion checked against the printed outputs, after re-running the notebook on our own machine.

What we changed after review: see AI_AUDIT S3-1 to S3-6 (unsourced R² claim, biased mutual-information reference, unconstrained stacking weights, model selected on the test set, misread learning curve, zero-variance t-test).

Note: the prompt gives no task, no constraint and no output format; all the specification sat in the attachments. The cost shows in the audit: six flaws had to be caught after the fact, and each one corresponds to a constraint a better prompt would have stated (leakage boundaries, sourcing rule, selection on CV only). The next prompt applies this.


Author: Maël

Prompt (verbatim): « Context: ML course project, regression on picking_time_seconds (Kaggle Logistics Warehouse, 2,563 training rows, 18 features, no detected signal). Cell 14 of notebooks/ML_Project.ipynb wraps pytorch-tabnet's TabNetRegressor in a scikit-learn estimator (TabNetSk) and evaluates it with 5-fold CV. Review this choice and this code: 1. Is TabNet a defensible out-of-syllabus choice for this dataset size? […] 2. Leakage: does any step (early stopping set, preprocessing, feature importances) use data from the validation fold? 3. Are the hyperparameters (n_d=n_a=8, n_steps=3, lambda_sparse=1e-3, patience=20) reasonable for 2,563 rows? […] 4. Is the wrapper compatible with sklearn's clone() rules? Answer point by point: verdict, line concerned, reason. Do not invent results. »

Context given to the model: dataset size, number of features, the fact that no signal had been detected, the cell to review.

Constraints we checked in the output:
every paper cited was opened (arXiv:1908.07442, 2106.03253, 2207.08815); Grinsztajn et al. did not benchmark TabNet itself, so it only supports the general claim about neural networks;
the claim that feature importances are computed on training data was checked in the pytorch-tabnet 4.1.0 source;
the clone() and inheritance-order claims were checked by running clone() and is_regressor() on the wrapper;
statements given as expectations (effect of tuning) were kept as hypotheses, not results.

What we changed after review: inheritance order fixed in cell 14 (RegressorMixin before BaseEstimator), see AI_AUDIT S3-7. Tuning TabNet in nested CV was noted as a limitation, not run.

Note: this prompt states the leakage boundaries, the sourcing rule and the output format, which the first prompt left implicit. The review found no leakage, one real defect (wrapper inheritance order) and one fairness limitation (TabNet not tuned like the other models).
