---
name: kaggle-context-residuals
description: Use when a tabular value may be anomalous given the other fields or when classes differ in dependence despite similar marginals. Covers cross-fitted residuals and shuffled controls.
---

# Kaggle context residuals

Ask whether a value is surprising **for this row**. For example, two people earning the same amount may have different roles and experience. Keep the raw amount in all arms. Fix a small set of relationships from the schema before viewing holdout effects.

## Build a label-free control first

1. Let v be the response column and C a small context. Exclude v and all its derivatives from C. Check for duplicate entities and temporal leakage. Use the same outer and inner boundaries as the supervised model.
2. On each inner fit, compute group count n, sum and sum of squares. For sparse groups shrink the mean and second moment separately toward their inner-fit global counterparts with a fixed pseudo-count a. Set m = (sum + a global_mean)/(n+a) and s = sqrt(max(second_moment - m², variance_floor)). Choose the floor in squared measurement units. For unseen groups use global estimates. For richer context use an inner-fit regressor to predict v.
3. Emit clipped signed and absolute standardized residuals for the held-out inner rows. Use all outer fitting rows to compute the outer validation and test maps. For categorical v use a smoothed log frequency ratio. With p the fit marginal of the observed value, log((count(v,C)+a p)/((n+a)p)) is zero for an unseen context. Smooth the marginal or define an explicit unknown outcome. Keep support separate.
4. Check a hand-computed cell. Change one held-out response and ensure its predicted mean is unchanged. Its residual should change. Perturb all target labels and check that the label-free feature matrix stays identical with frozen folds. Hold all dimensions, normalization, dropout, random draws and initial weights constant by zeroing unused slots. Compare zero, residual, residual plus surprise, and only then supervised variants. If a channel replaces support, report that confound.

## Isolate dependence beyond marginals

For a binary task, inside each fit partition and class, generate fake rows by independently permuting **fields** across examples. Move one-hot blocks, missing flags and dependent transforms with the parent field or recompute afterward. Compare real vs fake with equal priors in both classes. Cross-fit these discriminators. For each query predict both logits without using its class. Under ideal calibration their difference estimates the class-specific joint-density contrast remaining after marginal effects. Use it as a diagnostic feature, especially if interactions matter. Compare against a model with the marginals alone. Synthetic constraints broken by shuffling can trivially identify fakes in both classes. Inspect that failure before trusting the contrast.

See [Deotte's Q-FT v2 discussion](https://www.kaggle.com/competitions/playground-series-s6e10/discussion/751334) and [dependence experiment](https://github.com/cdeotte/kaggle-playground-solutions/blob/c1d4b2c6dfd77cc53005fb1084ac6a8a5b499e20/s6e9_ev_purchases/models/neural_contrasts/copula_density.py). Implement independently with authorized fit rows and private evaluation only.
