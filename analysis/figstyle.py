import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

COL, FULL = 3.5, 7.16
C = {"ours": "#B0122E", "ours2": "#1F2A80", "base": "#8B4513", "fm": "#E3742B", "gold": "#E8A800", "red": "#E0242B",
     "grey": "#7A7A7A", "chance": "#9A9A9A"}
MARK = {"ours": "o", "ours2": "s", "base": "D", "fm": "^", "gold": "v", "red": "p"}


def use():
    plt.rcParams.update({
        "font.family": "serif", "font.serif": ["Times New Roman", "Times", "STIXGeneral"], "mathtext.fontset": "stix",
        "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8, "xtick.labelsize": 8, "ytick.labelsize": 8,
        "legend.fontsize": 8, "legend.frameon": True, "legend.edgecolor": "black", "legend.fancybox": False,
        "legend.framealpha": 1.0, "legend.borderpad": 0.3, "legend.handlelength": 1.6, "legend.columnspacing": 1.0,
        "axes.linewidth": 0.6, "axes.grid": True, "grid.linestyle": ":", "grid.linewidth": 0.5, "grid.color": "#B0B0B0",
        "xtick.direction": "in", "ytick.direction": "in", "xtick.top": True, "ytick.right": True,
        "xtick.major.size": 3, "ytick.major.size": 3, "xtick.minor.size": 1.5, "ytick.minor.size": 1.5,
        "xtick.major.width": 0.6, "ytick.major.width": 0.6, "lines.linewidth": 1.0, "lines.markersize": 4,
        "lines.markeredgewidth": 0.9, "axes.axisbelow": True, "pdf.fonttype": 42, "ps.fonttype": 42,
        "savefig.dpi": 600, "figure.dpi": 150, "axes.labelpad": 2,
    })


def row3(fig, y0, s=0.74, left=0.40, gap=0.43):
    W, H = fig.get_size_inches()
    return [fig.add_axes([(left + k * (s + gap)) / W, y0 / H, s / W, s / H]) for k in range(3)]


def labels_under(fig, axes, labels, dy=0.52):
    W, H = fig.get_size_inches()
    for a, t in zip(axes, labels):
        b = a.get_position()
        fig.text((b.x0 + b.x1) / 2, b.y0 - dy / H, t, ha="center", va="top", fontsize=8)


def line(ax, x, y, key, label=None, ls="-"):
    ax.plot(x, y, ls, color=C[key], marker=MARK.get(key, "o"), mfc="white", mec=C[key], label=label)
