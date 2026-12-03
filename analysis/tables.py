"""Tables I-IV of the paper from the result files.

    python -m analysis.tables

Writes results/tables/{main,ablation,further,holdback}.tex and results/tables/holdback_numbers.tex.
"""
import numpy as np

from analysis.common import (FOUNDATION_PARAMS, FURTHER, column, fmt_n, fmt_p, holm, load, model_params, paired)
from spatta.config import RESULTS

OUT = RESULTS / "tables"
HEAD = r"""\begin{table*}[t]
\centering
\caption{%s}
\label{%s}
\fontsize{8}{9.4}\selectfont\setlength{\tabcolsep}{2.2pt}
\begin{tabular}{lrcccccccc}
\toprule
 & & \multicolumn{4}{c}{no calibration} & \multicolumn{4}{c}{calibrated} \\
\cmidrule(lr){3-6}\cmidrule(lr){7-10}
%s & param. & accuracy & $\Delta$ & higher & $p$ & accuracy & $\Delta$ & higher & $p$ \\
\midrule
"""


def cell(x, ref, p, sd=True):
    if x is None:
        return "-- & -- & -- & --"
    t = paired(ref, x)
    acc = f"{x.mean():.1f} $\\pm$ {x.std(ddof=1):.1f}" if sd else f"{x.mean():.1f}"
    return f"{acc} & {t['delta']:+.1f} & {t['higher']}/{t['n']} & {fmt_p(p)}"


def block(rows, ref_x, ref_c, correct, sd=True):
    px = [paired(ref_x, x)["p"] for _, _, x, _ in rows]
    pc = [paired(ref_c, c)["p"] if c is not None else 1.0 for _, _, _, c in rows]
    if correct:
        px = holm(px)
        idx = [i for i, r in enumerate(rows) if r[3] is not None]
        adj = holm([pc[i] for i in idx])
        for i, a in zip(idx, adj):
            pc[i] = a
    lines = []
    for (name, params, x, c), p1, p2 in zip(rows, px, pc):
        right = cell(c, ref_c, p2, sd) if c is not None else "-- & -- & -- & --"
        lines.append(f"{name} & {params} & {cell(x, ref_x, p1, sd)} & {right}  \\\\")
    return "\n".join(lines)


MAIN_HEAD = r"""\begin{table*}[t]
\centering
\caption{%s}
\label{tab:main}
\fontsize{8}{9.4}\selectfont\setlength{\tabcolsep}{2.2pt}
\begin{tabular}{llrcccccccc}
\toprule
 & & & \multicolumn{4}{c}{no calibration} & \multicolumn{4}{c}{calibrated} \\
\cmidrule(lr){4-7}\cmidrule(lr){8-11}
  & model & param. & accuracy & $\Delta$ & higher & $p$ & accuracy & $\Delta$ & higher & $p$ \\
\midrule
"""


def end(note):
    return ("\\bottomrule\n\\end{tabular}\n\\par\\vspace{2pt}\\parbox{\\linewidth}{\\fontsize{7}{8.4}\\selectfont "
            + note + "}\n\\end{table*}\n")


def grouped(title, text):
    lines = text.split("\n")
    return "\n".join((f"\\multirow{{{len(lines)}}}{{*}}{{\\textit{{{title}}}}}" if i == 0 else "") + " & " + l
                     for i, l in enumerate(lines))


def main_table(P, n):
    s = load("cogitate", "spatta")
    pub, fm = load("cogitate", "published"), load("cogitate", "foundation")
    ref_x, ref_c = column(s, "spatta", P), column(s, "cal", P)
    q = lambda d, k: column(d, k, P)
    fp = {k: fmt_n(v) for k, v in FOUNDATION_PARAMS.items()}
    published = [("EEGNet", fmt_n(n["eegnet"]), q(pub, "eegnet_cross"), q(pub, "eegnet_ft")),
                 ("ShallowNet", fmt_n(n["shallow"]), q(pub, "shallow_cross"), q(pub, "shallow_ft")),
                 ("Conformer", fmt_n(n["conformer"]), q(pub, "conformer_cross"), q(pub, "conformer_ft")),
                 ("LaBraM", fp["labram"], q(fm, "labram_cross"), q(fm, "labram_ft")),
                 ("CBraMod", fp["cbramod"], q(fm, "cbramod_cross"), q(fm, "cbramod_ft"))]
    aligned = [("EEGNet + EA", fmt_n(n["eegnet"]), q(pub, "eegnet_ea_cross"), q(pub, "eegnet_ea_ft")),
               ("w-EEGNet + EA", fmt_n(n["eegnet_wide"]), q(pub, "eegnet_wide_ea_cross"), q(pub, "eegnet_wide_ea_ft")),
               ("ShallowNet + EA", fmt_n(n["shallow"]), q(pub, "shallow_ea_cross"), q(pub, "shallow_ea_ft")),
               ("Conformer + EA", fmt_n(n["conformer"]), q(pub, "conformer_ea_cross"), q(pub, "conformer_ea_ft")),
               ("CBraMod + EA", fp["cbramod"], q(fm, "cbramod_ea_cross"), q(fm, "cbramod_ea_ft"))]
    twin = load("cogitate", "sensor_twin")
    two = [("w-EEGNet + Conformer", fmt_n(n["sensor_twin"]), q(twin, "cross"), q(twin, "cal"))]
    cmp = load("cogitate", "input_transform_compare")
    un = lambda m: load("cogitate", f"input_transform_unlabeled_{m}")
    tta = [("w-EEGNet + EA + IT", fmt_n(n["eegnet_wide"]), q(cmp, "input_transform"), None),
           ("w-EEGNet + EA + Tent", fmt_n(n["eegnet_wide"]), q(cmp, "norm_affine"), None),
           ("w-EEGNet + EA + IT + Tent", fmt_n(n["eegnet_wide"]), q(cmp, "input_transform+norm_affine"), None),
           ("Conformer + EA + IT", fmt_n(n["conformer"]), q(un("conformer"), "spread1"), None),
           ("ShallowNet + EA + IT", fmt_n(n["shallow"]), q(un("shallow"), "spread1"), None)]
    ps = load("cogitate", "person_specific")
    own = [("shrinkage LDA", "--", q(ps, "slda"), q(ps, "slda")),
           ("xDAWN + TS, tuned", "--", q(ps, "xdawn_cv"), q(ps, "xdawn_cv")),
           ("xDAWN + TS", "--", q(ps, "xdawn"), q(ps, "xdawn")),
           ("Riemannian MDM", "--", q(ps, "mdm"), q(ps, "mdm")),
           ("EEGNet + EA", fmt_n(n["eegnet"]), q(ps, "eegnet_ea"), q(ps, "eegnet_ea"))]
    body = (grouped("Published", block(published, ref_x, ref_c, True)) + "\n\\midrule\n"
            + grouped("With EA", block(aligned, ref_x, ref_c, True)) + "\n\\midrule\n"
            + grouped("Two networks", block(two, ref_x, ref_c, False)) + "\n\\midrule\n"
            + grouped("EA + TTA", block(tta, ref_x, ref_c, False, sd=False)) + "\n\\midrule\n"
            + grouped("Person-specific", block(own, ref_x, ref_c, True, sd=False)) + "\n\\midrule\n")
    caption = f"Balanced Accuracy on {len(P)} Unseen Participants (\\%, Mean $\\pm$ SD)"
    note = ("EA: Euclidean alignment; TTA: test-time adaptation on the same unlabeled trials; IT: input transform; two "
            "networks: trained as SpaTTA without adaptation; person-specific: trained on the participant's calibration runs. "
            "$\\Delta$: SpaTTA minus decoder (pp); higher: participants with SpaTTA higher; $p$: Wilcoxon, Holm-corrected "
            "within the published, EA and person-specific groups.")
    return MAIN_HEAD % caption + body + " & " + spatta_row(n, ref_x, ref_c) + end(note)


def spatta_row(n, ref_x, ref_c):
    return (f"\\textbf{{SpaTTA}} & {fmt_n(n['spatta'])} & \\textbf{{{ref_x.mean():.1f}}} $\\pm$ {ref_x.std(ddof=1):.1f} & & & & "
            f"\\textbf{{{ref_c.mean():.1f}}} $\\pm$ {ref_c.std(ddof=1):.1f} & & &  \\\\\n")


def ablation_table(P, n):
    s, enc, twin = load("cogitate", "spatta"), load("cogitate", "encoders"), load("cogitate", "sensor_twin")
    q = lambda d, k: column(d, k, P)
    ref_x, ref_c = q(s, "spatta"), q(s, "cal")
    frozen = q(s, "cross")
    rows = [("without label-free adaptation", fmt_n(n["spatta"]), q(s, "cross"), None, ref_x, None),
            ("adaptation of the sensor-space encoder only", fmt_n(n["spatta"]), q(s, "tta"), None, ref_x, None),
            ("sensor-space encoder alone", fmt_n(n["sensor"]), q(enc, "sensor_x"), q(enc, "sensor_c"), frozen, ref_c),
            ("cortical-space encoder alone", fmt_n(n["cortical"]), q(enc, "cortical_x"), q(enc, "cortical_c"), frozen, ref_c),
            ("aligned sensor EEG in place of cortical grid", fmt_n(n["sensor_twin"]), q(twin, "cross"), q(twin, "cal"),
             frozen, ref_c)]
    px = holm([paired(r[4], r[2])["p"] for r in rows])
    cal_idx = [i for i, r in enumerate(rows) if r[3] is not None]
    pc_adj = holm([paired(rows[i][5], rows[i][3])["p"] for i in cal_idx])
    pc = {i: p for i, p in zip(cal_idx, pc_adj)}
    lines = []
    for i, (name, params, x, c, rx, rc) in enumerate(rows):
        right = cell(c, rc, pc[i]) if c is not None else "-- & -- & -- & --"
        lines.append(f"{name} & {params} & {cell(x, rx, px[i])} & {right}  \\\\")
    caption = f"Ablations on {len(P)} Participants (\\%, Mean $\\pm$ SD)"
    note = "Columns as in Table~\\ref{tab:main}; $p$: Holm-corrected over the rows."
    return (HEAD % (caption, "tab:abl", "configuration") + "\n".join(lines) + "\n\\midrule\n" + spatta_row(n, ref_x, ref_c)
            + end(note))


FURTHER_ROWS = [("wide EEGNet", "published", "eegnet_wide"), ("wide EEGNet + EA", "published", "eegnet_wide_ea"),
                ("EEGNet", "published", "eegnet"), ("EEGNet + EA", "published", "eegnet_ea"),
                ("ShallowConvNet", "published", "shallow"), ("ShallowConvNet + EA", "published", "shallow_ea"),
                ("EEG Conformer", "published", "conformer"), ("EEG Conformer + EA", "published", "conformer_ea"),
                ("CBraMod", "foundation", "cbramod"), ("CBraMod + EA", "foundation", "cbramod_ea"),
                ("LaBraM", "foundation", "labram")] + [(m, "deep", m) for m in
                ("EEGInceptionERP", "CTNet", "EEGSimpleConv", "EEGNeX", "MSVTNet", "Deep4Net", "EEGITNet", "IFNet")]


def further_values(ds):
    s = load(ds, "spatta")
    P = sorted(s)
    files = {f: load(ds, f) for f in ("published", "foundation", "deep")}
    vals = {"SpaTTA": (column(s, "spatta", P), column(s, "cal", P))}
    for name, f, key in FURTHER_ROWS:
        d = files[f]
        if f == "deep":
            vals[name] = (column(d, f"{key}_cross", P, "bacc"), column(d, f"{key}_cal", P, "bacc"))
        else:
            vals[name] = (column(d, f"{key}_cross", P), column(d, f"{key}_ft", P))
    return P, vals


def further_table():
    data = {ds: further_values(ds) for ds, _ in FURTHER}
    names = ["SpaTTA"] + [r[0] for r in FURTHER_ROWS]
    best = {(ds, j): max(names, key=lambda m: data[ds][1][m][j].mean()) for ds, _ in FURTHER for j in (0, 1)}
    lines = []
    for m in names:
        cells = []
        for ds, _ in FURTHER:
            for j in (0, 1):
                x = data[ds][1][m][j]
                v = f"{x.mean():.1f}"
                sd = f"{{\\tiny$\\pm${x.std(ddof=1):.1f}}}"
                cells.append((f"\\textbf{{{v}}}" if best[ds, j] == m else v) + sd)
        lines.append(f"{m} & " + " & ".join(cells) + " \\\\")
        if m == "SpaTTA":
            lines.append("\\addlinespace[2pt]")
    delta, higher, ps = [], [], []
    published = [m for m in names[1:] if not m.startswith("wide EEGNet")]
    for ds, _ in FURTHER:
        P, v = data[ds]
        for j in (0, 1):
            top = max(published, key=lambda m: v[m][j].mean())
            t = paired(v["SpaTTA"][j], v[top][j])
            delta.append(f"{t['delta']:+.1f}".replace("-", "$-$"))
            higher.append(f"{t['higher']}/{t['n']}")
            ps.append("$<$0.001" if t["p"] < 0.001 else (f"{t['p']:.3f}" if t["p"] < 0.01 else f"{t['p']:.2f}"))
    head = " & ".join(f"\\multicolumn{{2}}{{c}}{{{label} ({len(data[ds][0])})}}" for ds, label in FURTHER)
    rules = "".join(f"\\cmidrule(lr){{{2 + 2 * i}-{3 + 2 * i}}}" for i in range(len(FURTHER)))
    return (r"""\begin{table*}[t]
\centering
\caption{Balanced Accuracy on Six Further Datasets (\%, Mean $\pm$ SD)}
\label{tab:all}
\fontsize{8}{9.4}\selectfont\setlength{\tabcolsep}{3.2pt}
\begin{tabular}{l""" + "c" * 2 * len(FURTHER) + "}\n\\toprule\n & " + head + " \\\\\n" + rules + "\n"
            + "decoder & " + " & ".join(["none & cal."] * len(FURTHER)) + " \\\\\n\\midrule\n" + "\n".join(lines)
            + "\n\\addlinespace[2pt]\n"
            + "$\\Delta$ best & " + " & ".join(delta) + " \\\\\nhigher & " + " & ".join(higher) + " \\\\\n$p$ & "
            + " & ".join(ps) + " \\\\\n" + end("None, cal.: without and with calibration; participants in brackets. Bold: "
                                              "highest in the column; $\\Delta$ best: SpaTTA minus the best published "
                                              "decoder (pp); higher: participants with SpaTTA higher; $p$: Wilcoxon."))


def holdback_table():
    h = load("cogitate_holdback", "holdback")
    S = sorted(h)
    a = {k: 100 * np.array([h[s][k] for s in S]) for k in ("cross", "spatta", "cal", "eegnet_wide_ea", "cbramod_ea")}
    ms = lambda v: f"{v.mean():.1f}$\\pm${v.std(ddof=1):.1f}"
    rows = [f"P{i + 1} & {a['cross'][i]:.1f} & \\textbf{{{a['spatta'][i]:.1f}}} & {a['eegnet_wide_ea'][i]:.1f} & "
            f"{a['cbramod_ea'][i]:.1f} & {a['cal'][i]:.1f} \\\\" for i in range(len(S))]
    tab = (r"""\begin{table}[t]
\centering
\caption{Confirmatory Test on Held-Back Participants}
\label{tab:hold}
\footnotesize
\setlength{\tabcolsep}{3pt}
\begin{adjustbox}{max width=\columnwidth}
\begin{tabular}{lccccc}
\toprule
 & \multicolumn{4}{c}{without calibration} & with \\
\cmidrule(lr){2-5}
participant & $T{=}S{=}I$ & SpaTTA & w-EEGNet+EA & CBraMod+EA & SpaTTA \\
\midrule
""" + "\n".join(rows) + f"""
\\midrule
mean$\\pm$SD & {ms(a['cross'])} & \\textbf{{{ms(a['spatta'])}}} & {ms(a['eegnet_wide_ea'])} & {ms(a['cbramod_ea'])} & {ms(a['cal'])} \\\\
\\bottomrule
\\end{{tabular}}
\\end{{adjustbox}}

\\vspace{{2pt}}\\parbox{{\\columnwidth}}{{\\footnotesize Balanced accuracy (\\%) on the test runs, mean over the five locked fold models. $T{{=}}S{{=}}I$: SpaTTA without label-free adaptation.}}
\\end{{table}}
""")
    de, dc, dg = (a["spatta"] - a[k] for k in ("eegnet_wide_ea", "cbramod_ea", "cross"))
    p = lambda x, y: fmt_p(paired(x, y)["p"], 0.001).strip("$")
    macros = {"hbN": len(S), "hbNall": len(S), "hbCF": f"{a['spatta'].mean():.1f}", "hbCFsd": f"{a['spatta'].std(ddof=1):.1f}",
              "hbEEG": f"{a['eegnet_wide_ea'].mean():.1f}", "hbCBR": f"{a['cbramod_ea'].mean():.1f}",
              "hbCal": f"{a['cal'].mean():.1f}", "hbDE": f"{de.mean():.1f}", "hbDC": f"{dc.mean():.1f}",
              "hbDG": f"{dg.mean():.1f}", "hbHE": int((de > 0).sum()), "hbHC": int((dc > 0).sum()),
              "hbHG": int((dg > 0).sum()), "hbPE": p(a["spatta"], a["eegnet_wide_ea"]),
              "hbPC": p(a["spatta"], a["cbramod_ea"]), "hbPG": p(a["spatta"], a["cross"])}
    return tab, "".join(f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in macros.items())


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    P = sorted(load("cogitate", "spatta"))
    n = model_params()
    (OUT / "main.tex").write_text(main_table(P, n), encoding="utf-8")
    (OUT / "ablation.tex").write_text(ablation_table(P, n), encoding="utf-8")
    (OUT / "further.tex").write_text(further_table(), encoding="utf-8")
    tab, macros = holdback_table()
    (OUT / "holdback.tex").write_text(tab, encoding="utf-8")
    (OUT / "holdback_numbers.tex").write_text(macros, encoding="utf-8")
    print("wrote", sorted(p.name for p in OUT.iterdir()))


if __name__ == "__main__":
    main()
