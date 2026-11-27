"""Mosaic of histograms of MORDOR's stellar mass fractions.

M_star = M_thin + M_thick + M_pbulge + M_bulge + M_halo (MORDOR's stellar components of the bound
stars). Default: M_disc / M_star of every MORDOR galaxy, with M_disc = M_thin + M_thick + M_pbulge,
the quantity of MORDOR's IsDisc: a galaxy is a disc when it is above DISC_THRESHOLD (dashed line).
--thin-discs: M_thin / M_star of the MORDOR discs (IsDisc == 1).
Per-galaxy weighted histograms (weights = 1/N, N the galaxies of that model in the panel) on the
same bins between 0 and 1 for the three models at each snap in `cfg['mosaic_snaps']`; a dotted line at
each model's median, with the values in a legend at the top of the panel. Also prints 16th/50th/84th
percentiles per model per snap.
--ad-test: also prints, per snap, the k-sample Anderson-Darling test (scipy.stats.anderson_ksamp,
midrank variant) of the three models together and of each pair, with permutation p-values
(AD_RESAMPLES resamples, seed AD_SEED); models with fewer than AD_MIN_N galaxies are left out.

Reads the mordor_sample HDF5s produced by
`scripts/data/build_mordor_sample.py`.

Output: <fig_root>/morphology/disc_mass_fraction_histogram_mosaic_redshift.pdf
        or, with --thin-discs, mthin_over_mstar_histogram_mosaic_redshift_disc.pdf
"""

import argparse
import itertools
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))

from galaxy_sidm.io import load_config, load_flat
from galaxy_sidm.viz import panel_grid

DISC_THRESHOLD = 0.5
COMPONENTS = ("Mthin", "Mthick", "Mpbulge", "Mbulge", "Mhalo")
DISC = ("Mthin", "Mthick", "Mpbulge")
HEADROOM = 1.3
AD_MIN_N = 10
AD_RESAMPLES = 999
AD_SEED = 0


def ad_test(samples):
    """Print the k-sample Anderson-Darling test of all models in samples with at least AD_MIN_N values and of
    each pair of them."""
    use = {m: x for m, x in samples.items() if len(x) >= AD_MIN_N}
    for m, x in samples.items():
        if m not in use:
            print(f"  AD: {m} left out ({len(x)} < {AD_MIN_N} galaxies)")
    groups = ([tuple(use)] if len(use) > 2 else []) + list(itertools.combinations(use, 2))
    for g in groups:
        r = stats.anderson_ksamp([use[m] for m in g], variant="midrank",
                                 method=stats.PermutationMethod(n_resamples=AD_RESAMPLES, rng=AD_SEED))
        print(f"  AD {' vs '.join(g)}: statistic={r.statistic:.2f}  p={r.pvalue:.3f}")


def main():
    p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", type=Path, default=None)
    p.add_argument("--n-bins", type=int, default=20)
    p.add_argument("--thin-discs", action="store_true",
                   help="M_thin / M_star of the MORDOR discs (IsDisc == 1) instead of M_disc / M_star "
                        "of every galaxy.")
    p.add_argument("--ad-test", action="store_true",
                   help="Print the Anderson-Darling tests between the models (about 15 s in all).")
    p.add_argument("--out", type=Path, default=None)
    args = p.parse_args()

    cfg = load_config(args.config)
    scratch_mordor = Path(cfg["paths"]["scratch_mordor"])
    fig_root = Path(cfg["paths"]["fig_root"])
    snaps = list(cfg["mosaic_snaps"])
    models = list(cfg["models"])
    snap_z = {int(k): float(v) for k, v in cfg["snap_z"].items()}
    model_colors = {m: cfg["model_colors"][m] for m in models}
    bins = np.linspace(0, 1, args.n_bins + 1)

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

    fig, axes, _, left = panel_grid(len(snaps), (4, 5), sharex=False, sharey=False, constrained_layout=True)

    for j, snap in enumerate(snaps):
        ax = axes[j]
        z = snap_z.get(int(snap), float("nan"))
        print(f"\nz = {z:g}  (snap {snap})  {'M_thin' if args.thin_discs else 'M_disc'}/M_star percentiles (16, 50, 84):")
        samples, medians = {}, []
        for model in models:
            if model not in panel_data[snap]:
                continue
            arrs = panel_data[snap][model]
            total = sum(arrs[c] for c in COMPONENTS)
            good = total > 0
            if args.thin_discs:
                good &= np.asarray(arrs["IsDisc"]).astype(int) == 1
            if not good.any():
                continue
            mass = arrs["Mthin"] if args.thin_discs else sum(arrs[c] for c in DISC)
            x = mass[good] / total[good]
            weights = np.ones_like(x) / len(x)
            ax.hist(x, bins=bins, weights=weights,
                    histtype="step", lw=2, color=model_colors[model],
                    label=model)
            p16, p50, p84 = np.percentile(x, [16, 50, 84])
            samples[model] = x
            medians.append((ax.axvline(p50, ymax=1 / HEADROOM, color=model_colors[model], ls=":", lw=2), f"{p50:.2f}"))
            print(f"  {model}: median={p50:.3f}  "
                  f"[16, 84]=[{p16:.3f}, {p84:.3f}]  (N={len(x)})")
        if not args.thin_discs:
            ax.axvline(DISC_THRESHOLD, ymax=1 / HEADROOM, color="grey", ls="--", lw=1.5, label="disc threshold")
        if args.ad_test:
            ad_test(samples)
        ax.set_ylim(0, HEADROOM * ax.get_ylim()[1])
        ax.add_artist(ax.legend(*zip(*medians), title="median", loc="upper center", ncol=len(medians),
                                fontsize=11, title_fontsize=11, frameon=False, handlelength=1.5, columnspacing=1.0))
        ax.set_xlabel(r"$M_{\rm thin} / M_\star$" if args.thin_discs else r"$M_{\rm disc} / M_\star$", fontsize=16)
        ax.set_title(f"$z = {z:g}$", fontsize=16)
        ax.set_xlim(0, 1)
        ax.tick_params(labelsize=13)
    for ax in left:
        ax.set_ylabel("fraction of discs" if args.thin_discs else "fraction of galaxies", fontsize=16)
    axes[-1].legend(fontsize=12, loc="center left", bbox_to_anchor=(1.02, 0.5)).set_in_layout(False)

    name = ("mthin_over_mstar_histogram_mosaic_redshift_disc.pdf" if args.thin_discs
            else "disc_mass_fraction_histogram_mosaic_redshift.pdf")
    out_path = args.out or (fig_root / "morphology" / name)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    print(f"\n[plot_mthin_histogram_mosaic] saved {out_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
