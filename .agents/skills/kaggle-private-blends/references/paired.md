# Binary ROC AUC on paired predictions

Run from the repository root with Python 3.10 or newer. No dependencies or network access.

~~~bash
python .agents/skills/kaggle-private-blends/scripts/paired_auc.py private.csv
~~~

Provide one CSV with columns id, fold, y, reference and candidate. The y column is 0 or 1 with 1 positive. Higher finite predictions must favor 1. Include at least two folds, both classes in each fold and at least two rows per class overall. Prepare the file by joining validated predictions on immutable IDs and checking fold assignments independently. This script cannot authenticate the upstream fit.

Each positive receives the fraction of negatives it outranks with half credit for ties. Each negative receives the fraction of positives above it with the same tie rule. Both placement means equal AUC. Subtract placements on identical rows. The conditional standard error is the square root of the sum of the two sample variances of differences divided by the corresponding class sizes. Identical rankings must give zero change and zero interval width. A constant predictor has AUC 0.5. A two-fold example with both positives above both negatives has AUC 1.

Report all within-fold deltas and the pooled difference. This normal approximation is a diagnostic, especially fragile on small or dependent samples. It cannot certify generalization. See [Xu on AUC variance estimation](https://pure.johnshopkins.edu/en/publications/on-the-bias-in-the-auc-variance-estimate/) for mathematical context.
