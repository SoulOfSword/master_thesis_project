"""Concentration-mass relation of the haloes of the final sample.

One panel per redshift (galaxy_sidm.viz.panel_grid, z = 0 -> 5): c200 = R200c / r_-2 against M200c from
processed/concentration (scripts/data/compute_concentration.py: Einasto fits with free alpha to the bound dark matter,
3 epsilon_DM to R200c) for the final sample (mock.tables.final_sample). Per model, the median and the 16th-84th
percentiles of log c200 in BIN_DEX bins of log M200c with at least MIN_COUNT haloes (viz.style.running_percentiles);
the haloes themselves as points with SHOW_POINTS. Failed fits and final-sample galaxies missing from the files are
left out and counted in the printout.

Paper style as plot_tfr.py.

Output: figures/concentration/c200_m200.pdf

Usage:
  python scripts/plots/scaling/plot_concentration.py
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import LogLocator, NullFormatter, ScalarFormatter

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))

from galaxy_sidm.io import load_config, load_flat
from galaxy_sidm.mock.tables import MODELS, final_sample
from galaxy_sidm.viz import legend_entries, panel_grid
from galaxy_sidm.viz.style import running_percentiles

plt.rcParams.update({
    # paper font: bundled Computer Modern (cmr10) -- do NOT use usetex here
    "font.family": "serif",
    "font.serif": ["cmr10", "DejaVu Serif"],
    "mathtext.fontset": "cm",
    "axes.formatter.use_mathtext": True,
    "axes.unicode_minus": False,
    # legibility
    "axes.labelsize": 19,
    "axes.titlesize": 19,
    "xtick.labelsize": 15,
    "ytick.labelsize": 15,
    "legend.fontsize": 14,
    "xtick.direction": "in", "ytick.direction": "in",
    "xtick.top": True, "ytick.right": True,
    "xtick.major.size": 5.5, "ytick.major.size": 5.5,
})

SHOW_POINTS = False
BIN_DEX = 0.2
MIN_COUNT = 5


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--outdir", type=Path, default=ROOT / "figures" / "concentration")
    args = p.parse_args()

    cfg = load_config(None)
    colors = cfg["model_colors"]
    snap_z = {int(k): float(v) for k, v in cfg["snap_z"].items()}
    snaps = sorted(cfg["mosaic_snaps"], key=lambda s: snap_z[s])
    cdir = Path(cfg["paths"]["scratch_processed"]) / "concentration"
    groups, _ = final_sample(cfg)

    data = {}
    for model in MODELS:
        for snap in snaps:
            subs = groups.get((model, snap))
            if not subs:
                continue
            a, _ = load_flat(cdir / f"concentration_{model}_{snap:03d}.hdf5")
            keep = np.isin(a["halo_ids"], subs)
            ok = keep & a["success"].astype(bool) & (a["c200"] > 0)
            data[(model, snap_z[snap])] = (np.log10(a["M200c"][ok]), np.log10(a["c200"][ok]))
            print(f"z = {snap_z[snap]:g} {model:6s}: {int(ok.sum())} haloes, {int((keep & ~ok).sum())} failed fits, "
                  f"{len(subs) - int(keep.sum())} of the final sample missing; median c200 "
                  f"{10 ** np.median(np.log10(a['c200'][ok])) if ok.any() else float('nan'):.2f}")

    logM_all = np.concatenate([x for x, _ in data.values()])
    edges = np.arange(np.floor(logM_all.min() / BIN_DEX) * BIN_DEX, logM_all.max() + BIN_DEX, BIN_DEX)
    fig, axes, bottom, left = panel_grid(len(snaps), (16 / 3, 5), constrained_layout=True)
    for ax, snap in zip(axes, snaps, strict=True):
        z = snap_z[snap]
        for model in MODELS:
            if (model, z) not in data:
                continue
            x, y = data[(model, z)]
            if SHOW_POINTS:
                ax.scatter(x, 10 ** y, s=12, c=colors[model], lw=0, alpha=0.4, zorder=2, rasterized=True)
            mid, q = running_percentiles(x, y, edges, min_count=MIN_COUNT)
            if len(mid):
                ax.plot(mid, 10 ** q[:, 1], c=colors[model], lw=2.4, zorder=3, label=model)
                ax.fill_between(mid, 10 ** q[:, 0], 10 ** q[:, 2], color=colors[model], alpha=0.15, lw=0, zorder=1)
        ax.set_yscale("log")
        ax.yaxis.set_major_locator(LogLocator(subs=(1, 2, 5)))
        ax.yaxis.set_major_formatter(ScalarFormatter())
        ax.yaxis.set_minor_formatter(NullFormatter())
        ax.set_title(rf"$z = {z:g}$")
    for ax in bottom:
        ax.set_xlabel(r"$\log_{10}\,M_{200c}\ \,[M_\odot]$")
    for ax in left:
        ax.set_ylabel(r"$c_{200} = R_{200c}\,/\,r_{-2}$")
    axes[-1].legend(*legend_entries(axes, MODELS), frameon=False, loc="upper right")

    args.outdir.mkdir(parents=True, exist_ok=True)
    out = args.outdir / "c200_m200.pdf"
    fig.savefig(out, dpi=250)
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
