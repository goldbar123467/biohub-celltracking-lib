---
name: kaggle-private-blends
description: Use for adding a model to a Kaggle ensemble, auditing out-of-fold scores, comparing fixed vs learned weights, or deciding whether a marginal improvement replicates.
---

# Kaggle private ensemble review

## Reconstruct the comparison

Pin the metric, improvement direction, baseline, incumbent, folds, minimum practical improvement and replication rule before running. Keep the original control fixed as the incumbent advances. Declare exploratory comparisons separately. Accept only owned outputs with input, code, config and split digests. Verify class direction, unique row IDs, exactly one held-out prediction per row, identical test order, no train/test overlap, complete folds and finite predictions. Refuse mismatched provenance. Never call leaderboard endpoints or infer weights from submissions.

## Protect the outer folds

For a fixed blend, specify the scale, weights and averaging order. For a binary logit blend clip probabilities before inverse sigmoid if needed. Average logits over seeds and fold models, then apply the sigmoid once if this is the declared rule. Probability averaging gives different answers. Multiclass inputs need consistent class order and reference scores.

For learned weights, selection or hill climbing, rebuild every base learner inside each outer fit. Obtain inner out-of-fold predictions for stacker training there. Fit any normalization, weight penalties, subset selection and calibration there too. Generate outer-holdout predictions with base fits that never touched its labels. A second split of a global OOF matrix is generally contaminated because other rows' base predictors may have trained on this outer holdout. Use a fixed blend if proper nesting exceeds the budget. Treat later adjustment on inspected folds as development.

## Measure what changed

- Compute new minus incumbent and new minus original control on the same rows. For ROC AUC report pooled and within-fold changes. Cross-fold score shifts can change the pooled statistic. For a metric where smaller is better, reverse the gain direction.
- For binary ROC AUC, use [the paired checker](references/paired.md) with an aligned private CSV. Its interval conditions on fixed predictions. It does not account for training variation, repeated entities or search over candidate blends. For dependent units use a suitable paired group or blocked procedure instead.
- Distinguish more seeds from a new split and both from fresh data. Compare individual seeds and their fixed average. Do not pick the best seed. Test a candidate's marginal contribution even if its standalone metric looks weak. Save failed and partial runs. Follow project-specific eligibility thresholds.
- Recreate a qualifying export independently, including class order, sample IDs, number of rows, strict bounds where applicable, read-back tolerance and hash. A file on disk is insufficient evidence of selection. Submission and final selection require separate authorization.

Method sources include [Deotte's Playbook](https://github.com/cdeotte/KGMON-Playbook-2026/tree/781a7a2c952d3a75b41dbe18c4f15998acc63eed), [logistic stacker](https://www.kaggle.com/code/cdeotte/gpu-logistic-regression-stacker) and [multiclass discussion](https://www.kaggle.com/competitions/playground-series-s6e4/writeups/2nd-place-claude-code-and-codex-gpu-logreg). Use only our own models and private validation.
