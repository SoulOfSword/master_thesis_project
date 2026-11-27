"""Mosaic of log M_star histograms per (model, snap).

For each snap in `cfg['mosaic_snaps']`, overlays stepped histograms of
log10(M_star) for the three models. Reads the mordor_sample HDF5s
produced by `scripts/data/build_mordor_sample.py`.

Bins: --bin-step dex wide from the least massive galaxy of the panel (all
models pooled; morphology.mass_bins), the same for all models and for
--disc-only, and the same grid as plot_dt_mosaic.py where that one is not
widened (z <= 3).

Output: <fig_root>/morphology/sample_histogram_mosaic_redshift.pdf
"""

import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))

from galaxy_sidm.io import load_config, load_flat
from galaxy_sidm.morphology import mass_bins
from galaxy_sidm.viz import panel_grid


def main():
    p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", type=Path, default=None)
    p.add_argument("--bin-step", type=float, default=0.2, help="Bin width in dex")
    p.add_argument("--disc-only", action="store_true",
                   help="Keep only MORDOR discs (IsDisc == 1) and tag the "
                        "output PDF with _disc.")
    p.add_argument("--out", type=Path, default=None)
    args = p.parse_args()

    cfg = load_config(args.config)
    scratch_mordor = Path(cfg["paths"]["scratch_mordor"])
    fig_root = Path(cfg["paths"]["fig_root"])
    snaps = list(cfg["mosaic_snaps"])
    models = list(cfg["models"])
    snap_z = {int(k): float(v) for k, v in cfg["snap_z"].items()}
    model_colors = {m: cfg["model_colors"][m] for m in models}

    panel_data = {snap: {} for snap in snaps}
    for snap in snaps:
        for model in models:
            path = (scratch_mordor / "samples"
                    / f"mordor_sample_{model}_{snap:03d}.hdf5")
            if not path.exists():
                print(f"MISSING: {path.name}")
                continue
            arrays, _ = load_flat(path)
            panel_data[snap][model] = arrays

    fig, axes, _, left = panel_grid(len(snaps), (4, 5), sharex=False, constrained_layout=True)

    for j, snap in enumerate(snaps):
        ax = axes[j]
        z = snap_z.get(int(snap), float("nan"))
        pooled = [np.log10(a["Mstar"][a["Mstar"] > 0]) for a in panel_data[snap].values()]
        bins = mass_bins(np.concatenate(pooled), args.bin_step)
        for model in models:
            if model not in panel_data[snap]:
                continue
            arrays = panel_data[snap][model]
            mstar = arrays["Mstar"]
            if args.disc_only:
                mstar = mstar[np.asarray(arrays["IsDisc"]).astype(int) == 1]
            mstar = mstar[mstar > 0]
            if len(mstar) == 0:
                continue
            ax.hist(np.log10(mstar), bins=bins, histtype="step",
                    lw=2, color=model_colors[model],
                    label=model)
        ax.set_xlabel(r"$\log_{10}(M_\star\;[M_\odot])$", fontsize=16)
        ax.set_title(f"$z = {z:g}$", fontsize=16)
        ax.tick_params(labelsize=13)
    for ax in left:
        ax.set_ylabel("N galaxies", fontsize=16)
    axes[-1].legend(fontsize=12)

    disc_tag = "_disc" if args.disc_only else ""
    out_path = args.out or (fig_root / "morphology"
                            / f"sample_histogram_mosaic_redshift{disc_tag}.pdf")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    print(f"[plot_sample_histogram_mosaic] saved {out_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
