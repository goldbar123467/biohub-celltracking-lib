---
name: kaggle-deotte-research
description: Use for reviewing Chris Deotte's Kaggle posts, write-ups or GitHub work and deciding what transfers to a new competition. Includes provenance, exclusions and a reusable experiment record.
---

# Kaggle method research

Start with the local experiment history. Identify an unresolved error pattern and the strongest relevant internal control. Read [the source map](references/methods.md) for routes into the original material. Avoid another pass over the same baseline under a new name.

## Bound the search

Only Chris Deotte's own Kaggle and GitHub material is a competition strategy source here. Verify the author on the post or kernel and check the file history in his repository. Avoid third-party contributions, embedded public model directories, replies, forks, borrowed predictions, weights and linked solutions by other authors. Extract the mechanism in your own words. Never run downloaded notebooks or import external solution code. Never fetch or record standings or use public scores, even for triage.

Distinguish a repository index, an inspected implementation and an article you actually read. A page title alone proves no method. When web search returns an empty article, inspect the rendered article body through a supported browser. Check the code path a training command actually reaches. On a refresh, compare revisions, including negative findings and missing dependencies. A list API can omit entries.

## Decide if it transfers

1. Write the data-generating assumption and a way to falsify it using authorized fitting rows. Do repeated values have stable meaning across folds? Is a record plausibly generated field by field? Are entities repeated across time?
2. Identify the input that made the original method possible. If it needs an external source table, test statistics, pretrained weights or another person's out-of-fold predictions, omit those inputs. Describe the new estimand when replacing them with fold-local evidence. Never infer shared data generation from competition branding.
3. Change one mechanism in our own implementation. Choose a matched placebo, failure test, split, metric, run budget and decision rule before training. For a non-tabular problem use the task's simulator, matched seeds or exact verifier. Skip tabular recipes when their assumptions fail.
4. Fill the [experiment record](references/record.md) in the project's appropriate private results location. Log a negative result with the same precision as a gain. Do not write private data into shared skills. The skill grants no permission to rent hardware, publish, submit or change selection.
