# Reusable private experiment record

Save one dated record per comparison. Link the result to the code revision. Keep this template free of project data.

| Stage | Record |
|---|---|
| Before | Question, prior result or failure, mechanism, author's source with file revision, omitted inputs, falsifiable expectation |
| Data | Allowed inputs, digests, counts, positive class or target units, row IDs, grouping or time policy, split digest, inner and outer seeds |
| Comparison | Frozen control and incumbent, one changed variable, placebo, prediction scale, primary metric and direction, minimum useful gain, uncertainty rule, replication rule |
| Compute | Code and config hashes, environment, hardware, seed list, smoke budget, hard resource cutoff, artifact retention policy |
| Verification | ID alignment, coverage, leakage perturbation, unknown rates, nonfinite checks, command, raw result hashes |
| Outcome | Each seed and split, paired differences, compute cost, failed fits, uncertainty limits, eligibility, decision and next discriminating test |

Keep exploratory, failed, pending and confirmed rows distinct. When a result is a miss, state which assumption it weakens. A future retry should identify a real change to the comparison. Link a verified export by digest, keeping competition selection separate.
