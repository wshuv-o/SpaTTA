"""Train SpaTTA on four folds, test on the fifth: no calibration, calibration, and label-free adaptation.

    python train.py
    python train.py --dataset leeerp
    python train.py --variant sensor_twin
    python train.py --seed 1
    python train.py --site-split --folds 0,1

Writes results/<dataset>/<variant>.json (balanced accuracy per participant: cross, cal, tta, spatta),
results/checkpoints/ and results/predictions/.
"""
import argparse
import json
import time

import numpy as np
import torch

from spatta.adaptation import adapt
from spatta.config import CHECKPOINTS, PREDICTIONS, RESULTS, Dataset
from spatta.data import Views, calibration_split
from spatta.training import balanced_accuracy, calibrate, predict, train

VARIANTS = {
    "spatta": dict(sens="wide", cort="conformer"),
    "spatta_conformer": dict(sens="conformer", cort="conformer"),
    "spatta_deep4": dict(sens="deep4", cort="deep4"),
    "sensor_twin": dict(sens="wide", cort="sensor_conformer"),
}


def variant(name):
    if name.startswith("spatta_bd_"):
        net = "bd_" + name[len("spatta_bd_"):]
        return dict(sens=net, cort=net)
    return VARIANTS[name]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="cogitate")
    ap.add_argument("--variant", default="spatta")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--folds", default="0,1,2,3,4")
    ap.add_argument("--site-split", action="store_true")
    a = ap.parse_args()

    ds = Dataset(a.dataset)
    cfg = {**variant(a.variant), "seed": a.seed}
    tag = a.variant + (f"_s{a.seed}" if a.seed else "") + ("_site" if a.site_split else "")
    out = RESULTS / a.dataset / f"{tag}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    (CHECKPOINTS / a.dataset).mkdir(parents=True, exist_ok=True)
    (PREDICTIONS / a.dataset).mkdir(parents=True, exist_ok=True)
    res = json.loads(out.read_text()) if out.exists() else {}
    fold_of = ds.folds(a.site_split)

    for k in map(int, a.folds.split(",")):
        test = [s for s in ds.subjects if fold_of[s] == k]
        if all(s in res for s in test):
            continue
        rest = [s for s in ds.subjects if fold_of[s] != k]
        nv = max(1, len(rest) // 10)
        val, tr = rest[:nv], rest[nv:]
        t0 = time.time()
        model = train(cfg, ds, Views(ds, tr), Views(ds, val))
        print(f"fold {k} trained {time.time() - t0:.0f}s", flush=True)
        torch.save(model.state_dict(), CHECKPOINTS / a.dataset / f"{tag}_fold{k}.pt")
        for s in test:
            ci, ti = calibration_split(ds, s)
            px, y = predict(model, Views(ds, [s], rows={s: ti}, cov_rows={s: ci}))
            pc, _ = predict(calibrate(model, ds, s, ci), Views(ds, [s], rows={s: ti}, cov_rows={s: ci}))
            pt = adapt(model, ds, s, ci, ti, cortical=False)
            ps = adapt(model, ds, s, ci, ti, cortical=True)
            res[s] = {"cross": balanced_accuracy(y, px.argmax(1)), "cal": balanced_accuracy(y, pc.argmax(1)),
                      "tta": balanced_accuracy(y, pt.argmax(1)), "spatta": balanced_accuracy(y, ps.argmax(1))}
            np.savez(PREDICTIONS / a.dataset / f"{tag}_{s}.npz", px=px, pc=pc, pt=pt, ps=ps, y=y)
            print(s, {m: round(v, 3) for m, v in res[s].items()}, flush=True)
            out.write_text(json.dumps(res, indent=1))

    ppl = sorted(res)
    print(tag, "n", len(ppl), {m: round(float(np.mean([res[s][m] for s in ppl])), 3) for m in ("cross", "cal", "spatta")})


if __name__ == "__main__":
    main()
