---
name: kaggle-conditional-rows
description: Use for structured-record classification with target-first likelihoods, masked-field prediction, order pooling, and supervised refinement. Includes causal and prior checks.
---

# Kaggle row likelihood

## Choose the statistical question

A target-last discriminator predicts the class from a full row. A target-first generative classifier estimates how likely that same row is under each proposed class. An order-free encoder uses field identities without positional embeddings and attends in both directions. Test the simplest discriminative model first. A plausible synthetic generator motivates a density experiment but does not establish that the generator is known.

## Implement a small original model

- Use the project's allowed data. Learn vocabulary counts, unknown policies, numeric scaling and class priors only on outer fitting rows. Freeze field encodings and guard against out-of-range codes. Derive digit groups from documented units and round-trip them. Shuffle whole groups, preserving internal token order. Log the seed and actual permutations.
- For the causal model the query at position j may see the proposed class, the field identifier and values strictly before j. Shift values by one. Shuffle and invert token order explicitly. Perturb values at and after j and compare every output logit through j before looking up the correct token. Repeat on a nontrivial permutation. A simultaneous bidirectional mask is a different objective.
- For a denoising control, mask an entire field including every digit, duplicate, bin and deterministic derivative. Pretrain on outer fit, then compare supervised fine-tuning with an equally trained scratch model. Never expose the true class at prediction time.
- For every row use identical field permutations for both classes. Let L[c,o] be the sum of the class-conditioned token log probabilities under order o. Count omitted terms by field. If unknown terms are omitted call the result a score. Unknown tokens can still affect later context. Use b = logit(fit prevalence) once per row.

~~~text
mean = b + mean_o(L[1,o] - L[0,o])
mixture = b + logsumexp_o L[1,o] - logsumexp_o L[0,o]
~~~

These answer different questions. The mixture averages densities before taking their ratio. Unit tests should cover identical classes returning b, a single order making both results agree, duplicating every order leaving both unchanged, class reversal with reversed prior negating the score, one row and a short final batch. For multiclass problems add log priors to each class before normalization.

## Measure incremental signal

Save the parent predictions, then fine-tune a copy with true-class negative log likelihood plus a predeclared multiple of binary cross entropy on the posterior log odds. Report loss normalization per token or row. Use the same examples and orders before and after. Compare the effect of doubling the readout orders separately from training longer or averaging weights. A continued density-only run with the same optimizer steps distinguishes a loss effect from additional training. Measure paired change in a frozen private ensemble and latency per row. No promotion from token loss alone.

See Deotte's [airline write-up](https://www.kaggle.com/competitions/playground-series-s6e10/writeups/1st-place-tfms-and-llms-with-tabular-data), [hybrid experiment](https://github.com/cdeotte/kaggle-playground-solutions/blob/5d5f00097880427e6642fc8a769ae053d2016131/s6e10_airline_satisfaction/models/gpt_hybrid/train.py) and [order-free discussion](https://www.kaggle.com/competitions/playground-series-s6e10/discussion/751334). Do not import solutions, external predictions or pretrained weights.
