"""Figures 2-4 of the paper and Supplementary Fig. S6 from the result files.

    python make_figures.py

Writes figures/fig_gap, fig_main_results, fig_brain and fig_results (.pdf and .png).
"""
import json

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from scipy import stats

from analysis import figstyle as st
from analysis.common import load
from analysis.statistics import TRIALS, averaged, predictions
from spatta.config import RESULTS, ROOT

OUT = ROOT / "figures"


def ci(a):
    a = 100 * np.asarray(a)
    return a.mean(0), stats.t.ppf(0.975, len(a) - 1) * a.std(0, ddof=1) / np.sqrt(len(a))


def fig_gap():
    fig = plt.figure(figsize=(st.COL, 1.72))
    ax = st.row3(fig, y0=0.62)
    lw = load("cogitate", "layerwise_calibration")
    g = {k: np.array([r[k] for r in lw.values()]) for k in ("cross", "spatial", "other", "all")}
    gain = (g["all"] - g["cross"]).mean()
    share = [100 * (g[k] - g["cross"]).mean() / gain for k in ("spatial", "other", "all")]
    ax[0].bar(np.arange(3), share, 0.6, color="white", edgecolor=st.C["ours"], hatch="////", lw=0.8)
    ax[0].set_xticks(range(3))
    ax[0].set_xticklabels(["S", "O", "A"])
    ax[0].set_ylim(0, 110)
    ax[0].set_yticks([0, 50, 100])
    ax[0].set_ylabel("Gain recovered (%)")
    ax[0].set_xlabel("Fine-tuned")
    ax[0].grid(axis="x", visible=False)
    lab = load("cogitate", "input_transform_labeled")
    S = sorted(lab)
    a0, a1 = (100 * np.array([lab[s][k] for s in S]) for k in ("aligned", "ideal_T"))
    ax[1].plot([25, 85], [25, 85], "--", color=st.C["grey"], lw=0.7)
    ax[1].plot(a0, a1, "o", mfc="white", mec=st.C["ours"], ms=2.3, mew=0.6, ls="none")
    ax[1].set_xlim(25, 85)
    ax[1].set_ylim(25, 85)
    ax[1].set_xticks([30, 50, 70])
    ax[1].set_yticks([30, 50, 70])
    ax[1].set_xlabel("Aligned (%)")
    ax[1].set_ylabel("+ transform (%)")
    cv = load("cogitate", "input_transform_curve")
    S = sorted(cv)
    ns, xs = ["10", "20", "40", "80", "all"], [10, 20, 40, 80, 160]
    for mode, key in (("T", "ours"), ("all", "base")):
        arr = 100 * np.array([[cv[s][f"{mode}_{n}"] for n in ns] for s in S])
        mu, h = arr.mean(0), 1.96 * arr.std(0, ddof=1) / np.sqrt(len(S))
        st.line(ax[2], xs, mu, key)
        ax[2].fill_between(xs, mu - h, mu + h, color=st.C[key], alpha=0.12, lw=0)
    ax[2].axhline(100 * np.mean([cv[s]["none"] for s in S]), ls=":", color=st.C["grey"], lw=0.9)
    ax[2].set_xscale("log")
    ax[2].set_xticks([10, 40, 160])
    ax[2].set_xticklabels(["10", "40", "all"])
    ax[2].minorticks_off()
    ax[2].set_ylim(43, 62)
    ax[2].set_yticks([45, 50, 55, 60])
    ax[2].set_xlabel("Labeled trials")
    ax[2].set_ylabel("Accuracy (%)")
    hd = [Line2D([], [], color=st.C[k], marker=st.MARK[k], mfc="white", mec=st.C[k]) for k in ("ours", "base")]
    fig.legend(hd, ["input transform only", "all weights"], loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.0))
    st.labels_under(fig, ax, ["(a)", "(b)", "(c)"], dy=0.40)
    fig.savefig(OUT / "fig_gap.pdf")
    fig.savefig(OUT / "fig_gap.png", dpi=250)
    plt.close(fig)


def fig_main_results():
    s = load("cogitate", "spatta")
    people = sorted(s)
    P = predictions(people)
    x0 = 100 * np.array([s[p]["cross"] for p in people])
    x1 = 100 * np.array([s[p]["spatta"] for p in people])
    ent = []
    for p in people:
        mu = P[p]["px"].mean(0)
        ent.append(float(-(mu * np.log(mu + 1e-12)).sum() / np.log(len(mu))))
    fe = load("cogitate", "fewer_electrodes")
    ne = ["64", "32", "19", "8"]
    acc = {k: np.array([[100 * fe[p][n][k] for n in ne] for p in people]) for k in ("sensor", "cortical", "fused")}
    fig = plt.figure(figsize=(st.COL, 1.80))
    ax = st.row3(fig, y0=0.62)
    ax[0].plot([25, 85], [25, 85], "--", color=st.C["grey"], lw=0.7)
    ax[0].plot(x0, x1, st.MARK["ours"], mfc="white", mec=st.C["ours"], ms=2.3, mew=0.6, ls="none")
    ax[0].set_xlim(25, 85)
    ax[0].set_ylim(25, 85)
    ax[0].set_xticks([30, 50, 70])
    ax[0].set_yticks([30, 50, 70])
    ax[0].set_xlabel("Without (%)")
    ax[0].set_ylabel("With adaptation (%)")
    ax[1].axhline(0, color=st.C["grey"], lw=0.7, ls="--")
    ax[1].plot(ent, x1 - x0, st.MARK["ours"], mfc="white", mec=st.C["ours"], ms=2.3, mew=0.6, ls="none")
    ax[1].set_xlabel("Entropy of mean\nprediction")
    ax[1].set_ylabel("Gain (pp)")
    xs = np.array([64, 32, 19, 8])
    for k, key in (("sensor", "base"), ("cortical", "ours2"), ("fused", "ours")):
        m = acc[k].mean(0)
        h = stats.t.ppf(0.975, len(people) - 1) * acc[k].std(0, ddof=1) / np.sqrt(len(people))
        st.line(ax[2], xs, m, key)
        ax[2].fill_between(xs, m - h, m + h, color=st.C[key], alpha=0.12, lw=0)
    ax[2].set_xscale("log", base=2)
    ax[2].set_xticks([8, 19, 32, 64])
    ax[2].set_xticklabels(["8", "19", "32", "64"])
    ax[2].minorticks_off()
    ax[2].invert_xaxis()
    ax[2].set_ylim(25, 55)
    ax[2].set_yticks([30, 40, 50])
    ax[2].set_xlabel("Electrodes")
    ax[2].set_ylabel("Accuracy (%)")
    hd = [Line2D([], [], color=st.C[k], marker=st.MARK[k], mfc="white", mec=st.C[k]) for k in ("ours", "ours2", "base")]
    fig.legend(hd, ["SpaTTA", "cortical-space", "sensor-space"], loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.0))
    st.labels_under(fig, ax, ["(a)", "(b)", "(c)"], dy=0.46)
    fig.savefig(OUT / "fig_main_results.pdf")
    fig.savefig(OUT / "fig_main_results.png", dpi=250)
    plt.close(fig)


def fig_brain():
    from analysis.cortex import render
    rel = np.load(RESULTS / "cogitate" / "cortical_relevance.npz")["rel"]
    occ = json.loads((RESULTS / "cogitate" / "cortical_masking.json").read_text())
    pp = occ["per_participant"]
    ppl = sorted(pp)
    keys, classes, lobes = ["ours", "ours2", "gold", "base"], ["face", "object", "letter", "false font"], \
        ["occipital", "temporal", "parietal", "frontal"]
    full = np.array([pp[s]["full"] for s in ppl])
    only = {l: np.array([pp[s][f"only_{l}"] for s in ppl]) for l in lobes}
    out = {l: np.array([pp[s][f"out_{l}"] for s in ppl]) for l in lobes}
    ws = occ["win_start_ms"]
    win = np.array([[pp[s][f"win_{(w + 100) // 10}"] for w in ws] for s in ppl])
    roi = np.array([pp[s]["roi_course"] for s in ppl])
    H, W = 3.05, st.COL
    fig = plt.figure(figsize=(W, H))
    m = rel.mean(0)
    m = m / np.percentile(m, 99.5)
    lo, hi = np.percentile(m, 85), 1.0
    for j, (h, v) in enumerate(((0, "lateral"), (1, "lateral"), (1, "ventral"))):
        a = fig.add_axes([j * 1.0 / W, 2.12 / H, 0.97 / W, 0.88 / H])
        a.imshow(render(m, h, v, cmap="hot", vmin=lo - 0.35 * (hi - lo), vmax=hi + 0.2 * (hi - lo), thr=lo))
        a.axis("off")
    cmh = mpl.colors.LinearSegmentedColormap.from_list("t", mpl.colormaps["hot"](np.linspace(0.35 / 1.55, 1.35 / 1.55, 64)))
    cb = fig.colorbar(mpl.cm.ScalarMappable(cmap=cmh), cax=fig.add_axes([3.0 / W, 2.25 / H, 0.06 / W, 0.62 / H]))
    cb.set_ticks([0, 1])
    cb.set_ticklabels(["top\n15%", "max"])
    cb.ax.tick_params(length=0, pad=1.5, labelsize=6)
    cb.outline.set_linewidth(0.4)
    ax = st.row3(fig, y0=0.55)
    t = np.arange(roi.shape[2]) * 10 - 100
    for c in range(len(classes)):
        mu = roi[:, c].mean(0)
        hh = stats.t.ppf(0.975, len(roi) - 1) * roi[:, c].std(0, ddof=1) / np.sqrt(len(roi))
        ax[0].plot(t, mu, color=st.C[keys[c]], lw=0.9)
        ax[0].fill_between(t, mu - hh, mu + hh, color=st.C[keys[c]], alpha=0.12, lw=0)
    ax[0].axvline(0, color=st.C["grey"], lw=0.6, ls="--")
    ax[0].set_xlim(-100, 690)
    ax[0].set_xticks([0, 300, 600])
    ax[0].set_xlabel("Time (ms)")
    ax[0].set_ylabel("Response (a.u.)")
    x, w = np.arange(4), 0.38
    mo, mr = [ci(only[l]) for l in lobes], [ci(out[l]) for l in lobes]
    err = {"lw": 0.6, "capsize": 1.2}
    ax[1].bar(x - w / 2, [v[0] for v in mo], w, yerr=[v[1] for v in mo], color="white", edgecolor=st.C["ours"],
              hatch="////", lw=0.7, error_kw=err)
    ax[1].bar(x + w / 2, [v[0] for v in mr], w, yerr=[v[1] for v in mr], color="white", edgecolor=st.C["ours2"],
              hatch="\\\\\\\\", lw=0.7, error_kw=err)
    mf, _ = ci(full)
    ax[1].axhline(mf, color="black", lw=0.7)
    ax[1].axhline(25, color=st.C["grey"], lw=0.7, ls="--")
    ax[1].set_xticks(x)
    ax[1].set_xticklabels(["O", "T", "P", "F"])
    ax[1].set_ylim(15, 52)
    ax[1].set_yticks([20, 30, 40, 50])
    ax[1].set_xlabel("Lobe")
    ax[1].set_ylabel("Accuracy (%)")
    ax[1].grid(axis="x", visible=False)
    mu, hh = ci(win)
    tc = np.array(ws) + 50
    ax[2].plot(tc, mu, color=st.C["ours"], marker="o", mfc="white", ms=2.5)
    ax[2].fill_between(tc, mu - hh, mu + hh, color=st.C["ours"], alpha=0.12, lw=0)
    ax[2].axhline(mf, color="black", lw=0.7)
    ax[2].axhline(25, color=st.C["grey"], lw=0.7, ls="--")
    ax[2].axvline(0, color=st.C["grey"], lw=0.6, ls="--")
    ax[2].set_xlim(-60, 700)
    ax[2].set_xticks([0, 300, 600])
    ax[2].set_ylim(20, 50)
    ax[2].set_yticks([20, 30, 40, 50])
    ax[2].set_xlabel("Window (ms)")
    ax[2].set_ylabel("Accuracy (%)")
    hd = [Line2D([], [], color=st.C[k]) for k in keys] + [
        Patch(facecolor="white", edgecolor=st.C["ours"], hatch="////"),
        Patch(facecolor="white", edgecolor=st.C["ours2"], hatch="\\\\\\\\")]
    fig.legend(hd, classes + ["lobe only", "lobe removed"], loc="center", ncol=3, bbox_to_anchor=(0.5, 1.62 / H),
               columnspacing=0.8, handlelength=1.4)
    fig.text(0.5, 2.08 / H, "(a)", ha="center", va="top")
    st.labels_under(fig, ax, ["(b)", "(c)", "(d)"], dy=0.40)
    fig.savefig(OUT / "fig_brain.pdf")
    fig.savefig(OUT / "fig_brain.png", dpi=250)
    plt.close(fig)


def fig_results():
    s, cb = load("cogitate", "spatta"), load("cogitate", "foundation")
    people = sorted(s)
    P = predictions(people)
    fig = plt.figure(figsize=(st.COL, 1.72))
    ax = st.row3(fig, y0=0.62)
    for a, (bk, ok, key) in zip(ax[:2], (("cbramod_cross", "spatta", "ours"), ("cbramod_ft", "cal", "ours2"))):
        b = 100 * np.array([cb[p][bk] for p in people])
        o = 100 * np.array([s[p][ok] for p in people])
        a.plot([25, 85], [25, 85], "--", color=st.C["grey"], lw=0.7)
        a.plot(b, o, st.MARK[key], mfc="white", mec=st.C[key], ms=2.3, mew=0.6, ls="none")
        a.set_xlim(25, 85)
        a.set_ylim(25, 85)
        a.set_xticks([30, 50, 70])
        a.set_yticks([30, 50, 70])
        a.set_xlabel("CBraMod (%)")
        a.set_ylabel("SpaTTA (%)")
    for key, kk in (("ps", "ours"), ("pc", "ours2")):
        K = []
        for p in people:
            rng = np.random.default_rng(0)
            K.append([averaged(P[p]["y"].astype(int), P[p][key], k, rng) for k in TRIALS])
        m, h = ci(np.array(K))
        st.line(ax[2], TRIALS, m, kk)
        ax[2].fill_between(TRIALS, m - h, m + h, color=st.C[kk], alpha=0.12, lw=0)
    ax[2].axhline(25, color=st.C["grey"], lw=0.8, ls="--")
    ax[2].set_xscale("log", base=2)
    ax[2].set_xticks([1, 4, 16])
    ax[2].set_xticklabels(["1", "4", "16"])
    ax[2].minorticks_off()
    ax[2].set_ylim(20, 100)
    ax[2].set_yticks([25, 50, 75, 100])
    ax[2].set_xlabel("Trials averaged")
    ax[2].set_ylabel("Accuracy (%)")
    hd = [Line2D([], [], color=st.C[k], marker=st.MARK[k], mfc="white", mec=st.C[k]) for k in ("ours", "ours2")]
    fig.legend(hd, ["no calibration", "calibrated"], loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.0))
    st.labels_under(fig, ax, ["(a)", "(b)", "(c)"], dy=0.40)
    fig.savefig(OUT / "fig_results.pdf")
    fig.savefig(OUT / "fig_results.png", dpi=250)
    plt.close(fig)


def main():
    OUT.mkdir(exist_ok=True)
    st.use()
    for f in (fig_gap, fig_main_results, fig_results, fig_brain):
        f()
        print("wrote", f.__name__[4:], flush=True)


if __name__ == "__main__":
    main()
