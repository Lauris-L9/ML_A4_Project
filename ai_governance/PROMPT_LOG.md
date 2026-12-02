# PROMPT_LOG.md – High-stakes prompts

Each entry: the prompt, the constraints given (schema, leakage boundaries, assumptions, fallback tests) and what we changed after review.
Requirement: 4 to 6 entries, at least 1 per student.

<!-- TODO Maxime: add at least one prompt -->
<!-- TODO Lloris: add at least one prompt -->

## Step 3

### P-S3 Step 3 implementation (Claude)
- **Author:** Maël
- **Prompt (verbatim):** "réalise le step3 stp" + uploaded notebook, Week 1 report, project guidelines and governance brief, then the dataset.
- **Context given to the model:** guidelines Step 3 checklist (limitations, advanced algorithms, learning/testing plan, ensembles, out-of-course algorithm with a reference paper, comparison with baseline); existing split (80/20, `random_state=42`) and 5-fold CV from Step 2.
- **Constraints we checked in the output:** same split and folds as Step 2; preprocessing inside the `Pipeline`; nested CV for tuned models; early-stopping set taken from the training part of each fold (never from the validation fold); test set used once; every reference checked on the publisher's page (AAAI, NeurIPS, Elsevier).
- **What we changed after review:** see AI_AUDIT S3-2 to S3-6.
- **Note:** our first prompt for this step was bare; the constraints above were imposed while auditing, not written in the prompt. For Step 4 we will write them into the prompt directly.
