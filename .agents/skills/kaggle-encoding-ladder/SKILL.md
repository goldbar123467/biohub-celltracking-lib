---
name: kaggle-encoding-ladder
description: Use for synthetic tabular feature engineering, digit or precision effects, high-cardinality keys, nested target encoding, conditional lift and sparse interaction checks.
---

# Kaggle encoding experiments

## Establish a representation control

Read the raw text for precision and missing tokens before converting. Inspect fit-only support, spacing, last digits, repeated values, gaps and category cardinalities. Check round-trip reconstruction. Keep ordinal magnitude distinct from equality. A suffix can reflect the exporter or row ordering. Quantify temporal, group and fold stability. Never treat an arbitrary row ID as evidence without a legitimate task-specific reason.

1. Start with raw fields, missing indicators and appropriate categorical treatment. Keep training and evaluation rows aligned by ID. Add one group of features per step.
2. Compare fixed physical bins with fit-only quantile edges. Add value frequency and log support separately. Test neighboring values with the center removed, including both endpoints. Do not smooth arbitrary category IDs by numeric distance.
3. For a measurement with a defensible resolution, test integer units, remainder, distance to the nearest grid point and a zero-remainder flag. If the grid must be learned, infer it within fit only. A nearest point in a training histogram need not recover any original source value. Compare to a frequency-only control.
4. For a dense model compare a raw z-score with continuous periodic features and a discrete lookup. Persist training vocabularies and an unknown bucket. For a tree model keep numeric thresholds available. Hold compute constant before comparing architectures.

## Isolate supervision

For each outer fit, make inner out-of-fold encodings for its training rows. Compute prevalence, counts, priors, clipping, learned bins and all tuning on the relevant fit partition. Refit maps on the full outer fit for its validation and test rows. Match group or time order at both levels.

For binary labels let e(k) = logit((positives(k)+a p)/(n(k)+a)) - logit(p), with a positive smoothing mass and p the fit prevalence. A missing key has zero evidence. Ensure both classes are present. For a pair test e(A,B) against its two marginals before adding a shrunk residual n/(n+b) times [e(A,B)-e(A)-e(B)]. This is an empirical feature. It can be nonzero even without a true interaction. Keep raw count separate from log support. Use collision-free keys with overflow and memory checks. For categorical targets compute all required class channels coherently.

Example with p=0.2, n=5, two positives and a=5 gives probability 0.3 and centered log odds about 0.539. An unseen pair contributes zero after support shrinkage. Test the arithmetic, flip the held-out group's labels, then verify that group's raw encoding is unchanged. Repeat at the outer level. Do feature selection inside the fit. Preserve a failed broad sweep to avoid rerunning it.

Source routes include [the churn write-up](https://www.kaggle.com/competitions/playground-series-s6e3/writeups/1st-place-gpt5-4-gemini3-1-claudeopus4-6-kgm), [nested encodings](https://www.kaggle.com/code/cdeotte/logistic-regression-w-target-encoding) and [numeric embeddings](https://www.kaggle.com/competitions/playground-series-s6e10/discussion/750009). Use original code, competition-authorized inputs and private validation.
