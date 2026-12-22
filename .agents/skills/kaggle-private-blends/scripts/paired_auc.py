"""Pure Python paired ROC AUC diagnostic on a previously aligned private CSV."""

import argparse
import csv
import json
from bisect import bisect_left, bisect_right
from math import isclose, isfinite, sqrt
from statistics import fmean, variance


def placements(y, values):
    if len(y) != len(values) or set(y) != {0, 1} or not all(map(isfinite, values)):
        raise ValueError("need aligned binary outcomes and finite predictions")
    pos = [p for c, p in zip(y, values, strict=True) if c == 1]
    neg = [p for c, p in zip(y, values, strict=True) if c == 0]

    def mid(q, x):
        return (bisect_left(q, x) + bisect_right(q, x)) / (2 * len(q))

    a, b = sorted(pos), sorted(neg)
    u = [mid(b, x) for x in pos]
    v = [1 - mid(a, x) for x in neg]
    if not isclose(fmean(u), fmean(v), abs_tol=1e-12):
        raise ValueError("inconsistent placements")
    return u, v


def compare(y, reference, candidate, fold):
    if len(y) != len(fold) or len(set(fold)) < 2:
        raise ValueError("need multiple aligned folds")
    a, b = placements(y, reference)
    c, d = placements(y, candidate)
    if min(len(a), len(b)) < 2:
        raise ValueError("need two observations per class")

    def term(u, v):
        return variance(x - z for x, z in zip(u, v, strict=True)) / len(u)

    se = sqrt(term(c, a) + term(d, b))
    gain = fmean(c) - fmean(a)
    deltas = {}
    for k in sorted(set(fold)):
        ix = [i for i, f in enumerate(fold) if f == k]

        def auc(p, ix=ix):
            return fmean(placements([y[i] for i in ix], [p[i] for i in ix])[0])

        deltas[k] = auc(candidate) - auc(reference)
    return {
        "reference": fmean(a),
        "candidate": fmean(c),
        "gain": gain,
        "conditional_95": [gain - 1.96 * se, gain + 1.96 * se],
        "fold_deltas": deltas,
    }


def read(stream):
    reader = csv.DictReader(stream)
    cols = {"id", "fold", "y", "reference", "candidate"}
    if (
        not reader.fieldnames
        or set(reader.fieldnames) != cols
        or len(reader.fieldnames) != len(cols)
    ):
        raise ValueError("expected exactly id,fold,y,reference,candidate")
    ids = set()
    y, ref, new, fold = [], [], [], []
    for row in reader:
        if None in row or None in row.values():
            raise ValueError("bad row width")
        key = row["id"].strip()
        group = row["fold"].strip()
        if not group or not key or key in ids:
            raise ValueError("empty fold or empty/duplicate id")
        ids.add(key)
        y.append(int(row["y"]))
        ref.append(float(row["reference"]))
        new.append(float(row["candidate"]))
        fold.append(group)
    return compare(y, ref, new, fold)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv_file")
    with open(parser.parse_args().csv_file, encoding="utf-8-sig", newline="") as stream:
        print(json.dumps(read(stream), indent=2, allow_nan=False))
