"""Numbers reported in the text: effect sizes and confidence intervals, calibration of the probabilities, abstention and
trial averaging, who benefits from adaptation, robustness, the gap analysis and the further datasets.

    python -m analysis.statistics

Writes results/statistics.json and prints each number with the section that reports it.
"""
import json

import numpy as np
from scipy.stats import friedmanchisquare, rankdata, spearmanr

from analysis.common import FURTHER, load, paired
from analysis.tables import FURTHER_ROWS, further_values
from spatta.config import RESULTS, Dataset

NB = 10000
TRIALS = [1, 2, 4, 8, 16]


def predictions(people):
    return {s: np.load(RESULTS / "predictions" / "cogitate" / f"spatta_{s}.npz") for s in people}


def stratified_bootstrap(d, people, fold_of, rng):
    groups = {}
    for s, v in zip(people, d):
        groups.setdefault(fold_of[s], []).append(v)
    groups = [np.array(v) for v in groups.values()]
    m, z = np.empty(NB), np.empty(NB)
    for b in range(NB):
        x = np.concatenate([v[rng.integers(0, len(v), len(v))] for v in groups])
        m[b], z[b] = x.mean(), x.mean() / x.std(ddof=1)
    return [100 * float(np.percentile(m, 2.5)), 100 * float(np.percentile(m, 97.5))], float(d.mean() / d.std(ddof=1))


def ece(p, y, bins=15):
    conf, hit, e = p.max(1), (p.argmax(1) == y).astype(float), 0.0
    for lo in np.linspace(0, 1, bins + 1)[:-1]:
        m = (conf > lo) & (conf <= lo + 1 / bins)
        if m.any():
            e += m.mean() * abs(hit[m].mean() - conf[m].mean())
    return float(e)


def temperature(p, T):
    q = np.exp(np.log(np.clip(p, 1e-8, 1)) / T)
    return q / q.sum(1, keepdims=True)


def fold_temperatures(P, people, fold_of):
    grid = np.linspace(0.5, 4, 71)
    out = {}
    for k in sorted(set(fold_of.values())):
        other = [s for s in people if fold_of[s] != k]
        nll = [np.mean(np.concatenate([-np.log(temperature(P[s]["ps"], t)[np.arange(len(P[s]["y"])), P[s]["y"]] + 1e-8)
                                       for s in other])) for t in grid]
        out[k] = float(grid[int(np.argmin(nll))])
    return out


def selective(y, p, keep=0.5):
    order = np.argsort(-p.max(1))[:max(4, int(round(keep * len(y))))]
    return np.mean([np.mean(p[order][y[order] == c].argmax(1) == c) for c in np.unique(y[order])])


def averaged(y, p, k, rng):
    if k == 1:
        return np.mean([np.mean(p[y == c].argmax(1) == c) for c in np.unique(y)])
    return np.mean([np.mean([p[rng.choice(np.where(y == c)[0], k, replace=False)].mean(0).argmax() == c
                             for _ in range(200)]) for c in range(p.shape[1])])


def main_comparisons(out, people, fold_of):
    s = load("cogitate", "spatta")
    pub, fm = load("cogitate", "published"), load("cogitate", "foundation")
    arms = {"without adaptation": ("spatta", s, "cross", None)}
    for k, name in (("eegnet", "EEGNet"), ("shallow", "ShallowNet"), ("conformer", "Conformer"),
                    ("eegnet_ea", "EEGNet + EA"), ("eegnet_wide_ea", "w-EEGNet + EA"), ("conformer_ea", "Conformer + EA")):
        arms[name] = ("published", pub, f"{k}_cross", f"{k}_ft")
    for k, name in (("cbramod", "CBraMod"), ("labram", "LaBraM"), ("cbramod_ea", "CBraMod + EA")):
        arms[name] = ("foundation", fm, f"{k}_cross", f"{k}_ft")
    rng = np.random.default_rng(0)
    out["effect_sizes"] = {}
    for setting, ref_key, idx in (("no calibration", "spatta", 2), ("calibrated", "cal", 3)):
        ref = np.array([s[p][ref_key] for p in people])
        for name, arm in arms.items():
            if arm[idx] is None:
                continue
            d = ref - np.array([arm[1][p][arm[idx]] for p in people])
            ci, dz = stratified_bootstrap(d, people, fold_of, rng)
            out["effect_sizes"][f"{setting}: SpaTTA vs {name}"] = {"diff_pp": 100 * float(d.mean()), "ci_pp": ci, "dz": dz}


def probability_calibration(out, people, fold_of):
    P = predictions(people)
    T = fold_temperatures(P, people, fold_of)
    y = np.concatenate([P[s]["y"] for s in people])
    out["ece"] = {"frozen": ece(np.concatenate([P[s]["px"] for s in people]), y),
                  "adapted": ece(np.concatenate([P[s]["ps"] for s in people]), y),
                  "adapted_temperature": ece(np.concatenate([temperature(P[s]["ps"], T[fold_of[s]]) for s in people]), y),
                  "temperatures": T}
    out["abstention_half"] = 100 * float(np.mean([selective(P[s]["y"], P[s]["ps"]) for s in people]))
    curves = []
    for s in people:
        rng = np.random.default_rng(0)
        curves.append([averaged(P[s]["y"].astype(int), P[s]["ps"], k, rng) for k in TRIALS])
    out["trial_averaging"] = dict(zip(TRIALS, (100 * np.mean(curves, 0)).tolist()))
    gain, entropy = [], []
    s = load("cogitate", "spatta")
    for p in people:
        mu = P[p]["px"].mean(0)
        entropy.append(float(-(mu * np.log(mu + 1e-12)).sum() / np.log(len(mu))))
        gain.append(s[p]["spatta"] - s[p]["cross"])
    rho, prho = spearmanr(entropy, gain)
    out["who_benefits"] = {"lowered": int((np.array(gain) < 0).sum()), "rho": float(rho), "p": float(prho)}


def robustness(out, people):
    s = load("cogitate", "spatta")
    ref = np.array([s[p]["spatta"] for p in people])
    calz = load("cogitate", "normalization")
    out["calibration_run_scales"] = paired(np.array([calz[p]["spatta"] for p in people]), ref)
    out["seeds"] = {f"s{k}": 100 * float(np.mean([v["spatta"] for v in load("cogitate", f"spatta_s{k}").values()]))
                    for k in (1, 2)}
    site = load("cogitate", "spatta_site")
    out["cross_site"] = {"spatta": 100 * float(np.mean([v["spatta"] for v in site.values()])),
                         "gain": paired(np.array([site[p]["spatta"] for p in sorted(site)]),
                                        np.array([site[p]["cross"] for p in sorted(site)]))}
    for m in ("eegnet_wide_ea", "cbramod_ea"):
        t = load("cogitate", f"tuned_{m}_published_site")["per_person"]
        q = sorted(set(t) & set(site))
        out["cross_site"][m] = paired(np.array([site[p]["spatta"] for p in q]), np.array([t[p]["cross"] for p in q]))
    for thr in ("0.001", "0.1"):
        t = load("cogitate", f"tuned_eegnet_wide_ea_published_thr{thr}")["per_person"]
        base = load("cogitate", "tuned_eegnet_wide_ea")["per_person"]
        q = sorted(set(t) & set(base))
        out[f"eig_thr_{thr}"] = 100 * float(np.mean([t[p]["cross"] for p in q]))


def gap(out):
    lw = load("cogitate", "layerwise_calibration")
    g = {k: np.array([r[k] for r in lw.values()]) for k in ("cross", "spatial", "other", "all")}
    gain = (g["all"] - g["cross"]).mean()
    out["calibration_gain_share"] = {k: 100 * float((g[k] - g["cross"]).mean() / gain) for k in ("spatial", "other", "all")}
    lab = load("cogitate", "input_transform_labeled")
    out["input_transform"] = {k: 100 * float(np.mean([r[k] for r in lab.values()])) for k in ("aligned", "ideal_T")}
    ad = load("cogitate", "input_transform_adapters")
    out["adapters"] = {k: 100 * float(np.mean([r[k] for r in ad.values()])) for k in next(iter(ad.values()))}
    out["split_half"] = {ds: load(ds, "input_transform_split")["within_mean"] for ds in ("cogitate", "leeerp", "leemi")}
    out["split_half_between"] = load("cogitate", "input_transform_split")["between_mean"]
    un = load("cogitate", "input_transform_unlabeled")
    out["unlabeled_spread"] = {k: 100 * float(np.mean([r[k] for r in un.values()])) for k in ("aligned", "spread0", "spread1")}


def cortical(out):
    m = load("cogitate", "cortical_masking")["per_participant"]
    out["lobe_removed_cost_pp"] = {lobe: 100 * float(np.mean([r["full"] - r[f"out_{lobe}"] for r in m.values()]))
                                   for lobe in ("parietal", "temporal", "occipital", "frontal")}
    out["localization_error_mm"] = load("cogitate", "point_spread")["summary"]["all"][0]


def further(out):
    names = ["SpaTTA"] + [r[0] for r in FURTHER_ROWS]
    ranks = {j: [] for j in (0, 1)}
    for ds, _ in FURTHER:
        _, v = further_values(ds)
        for j in (0, 1):
            ranks[j].append(rankdata([-v[m][j].mean() for m in names]))
        s = load(ds, "spatta")
        q = sorted(s)
        out.setdefault("further_adaptation", {})[ds] = paired(np.array([s[p]["spatta"] for p in q]),
                                                              np.array([s[p]["cross"] for p in q]))
    for j, arm in ((0, "none"), (1, "cal")):
        R = np.array(ranks[j])
        mean = R.mean(0)
        order = np.argsort(mean)
        out[f"mean_rank_{arm}"] = {names[i]: float(mean[i]) for i in order[:3]}
        out[f"friedman_p_{arm}"] = float(friedmanchisquare(*R.T).pvalue)


def main():
    ds = Dataset("cogitate")
    fold_of = ds.folds()
    people = sorted(load("cogitate", "spatta"))
    out = {}
    main_comparisons(out, people, fold_of)
    probability_calibration(out, people, fold_of)
    robustness(out, people)
    gap(out)
    cortical(out)
    further(out)
    (RESULTS / "statistics.json").write_text(json.dumps(out, indent=1, default=float))
    print(json.dumps(out, indent=1, default=lambda x: round(float(x), 4)))


if __name__ == "__main__":
    main()
