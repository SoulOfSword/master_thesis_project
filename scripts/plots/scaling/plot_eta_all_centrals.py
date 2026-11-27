"""TEST ONLY: all resolved z = 0 centrals in the eta_bar - eta_rot plane, with the method of Santos-Santos et al. (2020).

Not the main analysis (plot_eta.py: the final sample, disc-midplane circular velocities). Galaxies: every z = 0 central
with >= 1 star particle, CDM and vSIDM (SIDM1 has no z = 0 snapshot), from processed/vcirc_spherical_centrals
(scripts/data/compute_vcirc_spherical.py: V_c = sqrt(G M(<r) / r) of the SUBFIND-bound particles, V_max beyond the
dark-matter softening, r_fid = 2 (V_max / 70 km/s) kpc, eta_rot = V_fid / V_max, eta_bar = (V_bar_fid / V_fid)^2),
kept if resolved as in Santos-Santos et al.: the Power et al. (2003) convergence radius r_conv < r_fid, with the
threshold CONV_KAPPA (0.6: Power et al. 2003; 0.177: Ludlow et al. 2019) on
kappa = sqrt(200) / 8 * N / ln N * (rho_mean / rho_crit)^(-1/2), N and rho_mean of CONV_PARTICLES ('dm': the dark-matter
particles; 'all': all particles). No other selection. Galaxies left out (unresolved; non-finite or non-positive eta)
are counted in the printout.

One panel per model; points coloured by log10 M_star (bound stars, no wind particles), one colour scale for both
panels. Observations: MP26 exactly as in plot_eta.py's first figure (mp26_selection on z0_mass_range, the log M_star
range of our final-sample galaxies drawn there at z = 0; draw_mp26), so filled and open diamonds mean the same in both.
Paper style of plot_eta.py.

Output: figures/eta/eta_bar_eta_rot_all_centrals.pdf

Usage:
  python scripts/plots/scaling/plot_eta_all_centrals.py
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize
from matplotlib.ticker import LogLocator, NullFormatter, ScalarFormatter

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from galaxy_sidm.io import load_config, load_flat
from galaxy_sidm.mock.tables import final_sample
from plot_eta import draw_mp26, mp26_selection, z0_mass_range

CONV_KAPPA = 0.6          # 0.6 (Power et al. 2003) or 0.177 (Ludlow et al. 2019)
CONV_PARTICLES = "dm"     # dm or all
MODELS_Z0 = ("CDM", "vSIDM")
SNAP = 99
CMAP = "plasma"


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--indir", type=Path, default=None, help="default: <scratch_processed>/vcirc_spherical_centrals")
    p.add_argument("--outdir", type=Path, default=ROOT / "figures" / "eta")
    args = p.parse_args()
    if CONV_KAPPA not in (0.6, 0.177) or CONV_PARTICLES not in ("dm", "all"):
        raise ValueError(f"CONV_KAPPA must be 0.6 or 0.177 and CONV_PARTICLES 'dm' or 'all', not {CONV_KAPPA}, {CONV_PARTICLES!r}")

    cfg = load_config(None)
    indir = args.indir or Path(cfg["paths"]["scratch_processed"]) / "vcirc_spherical_centrals"
    print(f"resolved: r_conv(kappa = {CONV_KAPPA:g}, {CONV_PARTICLES} particles) < r_fid")
    data = {}
    for model in MODELS_Z0:
        a, _ = load_flat(indir / f"vcirc_spherical_{model}_{SNAP:03d}.hdf5")
        resolved = a[f"r_conv_{CONV_PARTICLES}_{CONV_KAPPA:g}"] < a["r_fid"]
        finite = np.isfinite(a["eta_rot"]) & np.isfinite(a["eta_bar"]) & (a["eta_bar"] > 0)
        keep = resolved & finite
        data[model] = (a["eta_bar"][keep], a["eta_rot"][keep], np.log10(a["M_star"][keep]))
        print(f"{model} z = 0: {len(resolved)} centrals with stars; {int(resolved.sum())} resolved, of which "
              f"{int((resolved & ~finite).sum())} with non-finite or non-positive eta left out; drawn {int(keep.sum())}; "
              f"V_max of the drawn {a['V_max'][keep].min():.0f}-{a['V_max'][keep].max():.0f} km/s")

    logm = np.concatenate([d[2] for d in data.values()])
    norm, cmap = Normalize(logm.min(), logm.max()), plt.get_cmap(CMAP)
    lo, hi = z0_mass_range(cfg, final_sample(cfg)[0])
    in_range, near, _ = mp26_selection(lo, hi)
    print(f"MP26: final-sample z = 0 range log M_star = [{lo:.2f}, {hi:.2f}]: {int(in_range.sum())} filled, {int(near.sum())} open")
    fig, axes = plt.subplots(1, len(MODELS_Z0), figsize=(5.5 * len(MODELS_Z0) + 1, 5.5), sharex=True, sharey=True,
                             constrained_layout=True)
    for ax, model in zip(axes, MODELS_Z0, strict=True):
        bar, rot, lm = data[model]
        ax.scatter(bar, rot, s=8, c=lm, cmap=cmap, norm=norm, lw=0, zorder=2, rasterized=True)
        draw_mp26(ax, in_range, near)
        ax.set_title(rf"{model}, $z = 0$")
        ax.set_xscale("log")
        ax.xaxis.set_major_locator(LogLocator(subs=(1, 2, 5)))
        ax.xaxis.set_major_formatter(ScalarFormatter())
        ax.xaxis.set_minor_formatter(NullFormatter())
        ax.set_xlabel(r"$\eta_{\rm bar}=(V_{\rm bar,fid}/V_{\rm fid})^2$")
    axes[0].set_ylabel(r"$\eta_{\rm rot}=V_{\rm fid}/V_{\rm max}$")
    axes[0].legend(loc="lower left", frameon=False)
    fig.colorbar(ScalarMappable(norm, cmap), ax=axes, label=r"$\log_{10}\,M_\star\ [M_\odot]$", pad=0.02)

    args.outdir.mkdir(parents=True, exist_ok=True)
    out = args.outdir / "eta_bar_eta_rot_all_centrals.pdf"
    fig.savefig(out, dpi=250)
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
