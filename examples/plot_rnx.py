"""Draw the R_NX(K) curves saved by compare.py.

    python examples/plot_rnx.py curves docs/rnx_sklearn.png --backend sklearn
"""

import argparse
import pathlib

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

SERIES = [
    ("random", "Random init. + EE", "#00b894"),
    ("pca", "PCA init. + EE", "#f47230"),
    ("eh", "Early hierarchization", "#257de0"),
]
NAMES = {"coil20": "COIL-20 (N = 1440)", "frey": "Frey faces (N = 1965)", "phoneme": "Phoneme (N = 4508)"}

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("curves", type=pathlib.Path)
p.add_argument("output", type=pathlib.Path)
p.add_argument("--backend", default="sklearn")
args = p.parse_args()

names = [n for n in NAMES if (args.curves / f"{n}_{args.backend}.npz").exists()]
fig, axes = plt.subplots(1, len(names), figsize=(3.8 * len(names), 3.6), sharey=True, squeeze=False)
for ax, name in zip(axes[0], names):
    data = np.load(args.curves / f"{name}_{args.backend}.npz")
    for key, label, color in SERIES:
        ax.plot(data["K"], 100 * data[key], color=color, lw=2, label=label)
    ax.set_xscale("log")
    ax.set_title(NAMES[name], fontsize=11, color="#191919")
    ax.set_xlabel("Neighborhood size K", color="#666666")
    ax.grid(axis="y", color="#e6e6e6", lw=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(colors="#666666", which="both", length=0)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color("#c8c8c8")
axes[0, 0].set_ylabel("$R_{NX}(K)$ (%)", color="#666666")
axes[0, 0].set_ylim(0, None)
fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="lower center", ncols=3, frameon=False)
fig.tight_layout(rect=(0, 0.08, 1, 1))
args.output.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(args.output, dpi=150)
