"""Each encoder of SpaTTA alone, without and with calibration, from the five fold models.

    python -m experiments.encoders

Writes results/cogitate/encoders.json (sensor_x, cortical_x, fused_x, sensor_c, cortical_c, fused_c).
"""
import json

import numpy as np
import torch
import torch.nn.functional as F

from spatta.config import RESULTS, Dataset
from spatta.data import Views, calibration_split, load
from spatta.folds import by_fold
from spatta.training import balanced_accuracy, calibrate


def encoder_probs(model, views):
    model.eval()
    P = [[], [], []]
    with torch.no_grad():
        for j in range(0, len(views.ix), 256):
            xs, xc, _ = views.batch(views.ix[j:j + 256])
            fused, logits = model(xs, xc)
            for p, l in zip(P, (logits[0], logits[1], fused)):
                p.append(F.softmax(l, 1).cpu())
    return [torch.cat(p).numpy() for p in P]


def main():
    ds = Dataset("cogitate")
    out = RESULTS / ds.name / "encoders.json"
    res = json.loads(out.read_text()) if out.exists() else {}
    for k, test, model in by_fold(ds, res):
        for s in test:
            ci, ti = calibration_split(ds, s)
            y = np.asarray(load(ds, s, "y"))[ti]
            ev = Views(ds, [s], rows={s: ti}, cov_rows={s: ci})
            x = encoder_probs(model, ev)
            c = encoder_probs(calibrate(model, ds, s, ci), ev)
            res[s] = {f"{name}_{arm}": balanced_accuracy(y, p.argmax(1))
                      for arm, probs in (("x", x), ("c", c)) for name, p in zip(("sensor", "cortical", "fused"), probs)}
            print(s, {q: round(v, 3) for q, v in res[s].items()}, flush=True)
            out.write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
