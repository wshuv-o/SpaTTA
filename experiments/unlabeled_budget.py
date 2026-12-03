"""Accuracy against the number of unlabeled trials of the new participant (first n calibration trials).

    python -m experiments.unlabeled_budget

Writes results/cogitate/unlabeled_budget.json (per participant and budget: [cross, spatta]).
"""
import json

import numpy as np

from spatta.adaptation import adapt
from spatta.config import RESULTS, Dataset
from spatta.data import Views, calibration_split, load
from spatta.folds import by_fold
from spatta.training import balanced_accuracy, predict

BUDGETS = [25, 50, 100, 200, 400, 0]


def main():
    ds = Dataset("cogitate")
    out = RESULTS / ds.name / "unlabeled_budget.json"
    res = json.loads(out.read_text()) if out.exists() else {}
    for k, test, model in by_fold(ds, res):
        for s in test:
            ci, ti = calibration_split(ds, s)
            ci = np.sort(ci)
            y = np.asarray(load(ds, s, "y"))[ti]
            r = {}
            for n in BUDGETS:
                c = ci if n == 0 or n >= len(ci) else ci[:n]
                px = predict(model, Views(ds, [s], rows={s: ti}, cov_rows={s: c}))[0]
                ps = adapt(model, ds, s, c, ti, cortical=True)
                r[str(n or len(ci))] = [balanced_accuracy(y, px.argmax(1)), balanced_accuracy(y, ps.argmax(1))]
                if n == 0:
                    r["all"] = r[str(len(ci))]
            res[s] = r
            print(s, {a: [round(x, 3) for x in b] for a, b in r.items()}, flush=True)
            out.write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
