"""Why the gas height cut is |z| < 5 z_1/2: analytic vertical profiles (left) and one simulated galaxy (right).

z_1/2 is the half-mass height of the gas: half of its mass lies within |z| < z_1/2.

Left: the fraction of a disc's mass that lies above |z|, against |z| / z_1/2, for the two
hydrostatic limits of an isothermal gas layer:
    sech^2(z / z0)          self-gravitating slab, z0 = c_s / sqrt(2 pi G rho_0);
                            z_1/2 = artanh(1/2) z0
    exp(-z^2 / (2 sigma^2)) gas held by a thicker stellar layer, sigma = c_s / sqrt(4 pi G rho_*);
                            z_1/2 = 0.6745 sigma
The dotted line marks 1% of the disc (99% kept), the dashed line the cut at 5 z_1/2.

Right: the galaxy GALAXY (model, snap, subID) with extraplanar gas added. Its own neutral hydrogen
(Hdecompose, mock.load_galaxy_gas) within R < 2 R_half_star of its disc plane, both taken from
processed/gas_kinematics, as mock.cube.disc_cut measures z_1/2; plus a layer spread evenly in |z|
between EXTRA_ZMIN and EXTRA_ZMAX holding a share of all the gas. Against that share: the heights
holding 90% and 95% of all the gas; the height holding the fraction of all the gas that equals 5 z_1/2
without added gas (the percentile cut that is the same as ours on the galaxy alone); and 5 z_1/2 with
z_1/2 measured on all the gas. The dotted line is the height holding 99% of the galaxy's own gas; the
shaded band is where the added gas sits.

Paper style as plot_tfr.py.

Usage:
  python scripts/plots/disc_quality/plot_height_cut.py
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.special import erf

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))

from galaxy_sidm.data.aida_tng import base_path
from galaxy_sidm.io import load_config, load_flat
from galaxy_sidm.mock import disc_coords, load_galaxy_gas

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

K_Z = 5.0
GALAXY = ("CDM", 67, 89867)       # a typical thin disc of the final sample with little gas above its cut
EXTRA_ZMIN, EXTRA_ZMAX = 2.0, 5.0  # kpc
SECH2_HALF = np.arctanh(0.5)      # z_1/2 / z0
GAUSS_HALF = 0.6744897501960817   # z_1/2 / sigma


def above_sech2(x):
    """Fraction of a sech^2 disc's mass above |z| = x z_1/2."""
    return 1 - np.tanh(SECH2_HALF * x)


def above_gauss(x):
    """Fraction of a Gaussian disc's mass above |z| = x z_1/2."""
    return 1 - erf(GAUSS_HALF * x / np.sqrt(2))


def galaxy_profile(cfg):
    """|z| (kpc, sorted) of GALAXY's neutral hydrogen within R < 2 R_half_star about its disc plane, their cumulative
    mass fraction, and the z_1/2 stored for the galaxy in processed/gas_kinematics."""
    model, snap, sub = GALAXY
    a, _ = load_flat(Path(cfg["paths"]["scratch_processed"]) / "gas_kinematics" / f"gas_kinematics_{model}_{snap:03d}.hdf5")
    i = list(a["halo_ids"]).index(sub)
    gas = load_galaxy_gas(base_path(cfg, model), snap, sub, h=float(cfg["cosmology"]["h"]))
    z, R = disc_coords(gas.xyz_g.to_value("kpc"), a["zhat"][i])
    inner = R < 2 * a["R_half_star"][i]
    order = np.argsort(np.abs(z[inner]))
    m = gas.mH_neutral_g.to_value("Msun")[inner][order]
    return np.abs(z[inner])[order], np.cumsum(m) / m.sum(), float(a["z_half"][i])


def mass_height(q, share, z, own):
    """Height (kpc) holding the fraction q of the galaxy's gas (cumulative fraction own on the heights z) plus the
    added layer, for the layer's share of all the gas."""
    m = (1 - share) * own + share * np.clip((z - EXTRA_ZMIN) / (EXTRA_ZMAX - EXTRA_ZMIN), 0, 1)
    return float(np.interp(q, m, z))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--outdir", type=Path, default=ROOT / "figures" / "disc_quality")
    args = p.parse_args()

    fig, (left, right) = plt.subplots(1, 2, figsize=(14, 5.6), constrained_layout=True)

    x = np.linspace(0, 8, 400)
    for frac, label, color in ((above_gauss, "Gaussian", "tab:blue"), (above_sech2, r"sech$^2$", "tab:orange")):
        x99 = float(np.interp(-0.01, -frac(x), x))
        left.plot(x, frac(x), color=color, lw=2.5, label=rf"{label}: 99% within ${x99:.1f}\,z_{{1/2}}$")
        left.plot(x99, 0.01, "o", color=color, ms=8, zorder=3)
        print(f"{label}: 99% within {x99:.2f} z_1/2; |z| < {K_Z:g} z_1/2 keeps {100 * (1 - frac(K_Z)):.2f}%")
    left.axhline(0.01, color="grey", ls=":", lw=1.5)
    left.axvline(K_Z, color="k", ls="--", lw=1.5, label=rf"cut at ${K_Z:g}\,z_{{1/2}}$")
    left.set_yscale("log")
    left.set_ylim(1e-4, 1)
    left.set_xlim(0, 8)
    left.set_xlabel(r"$|z|\,/\,z_{1/2}$")
    left.set_ylabel(r"fraction of the disc mass above $|z|$")
    left.legend(frameon=False, loc="lower left")

    cfg = load_config(None)
    z_gas, cum, z_half_stored = galaxy_profile(cfg)
    z = np.linspace(0, max(EXTRA_ZMAX + 1, z_gas[-1]), 400001)
    own = np.interp(z, z_gas, cum, left=0, right=1)
    print(f"{GALAXY}: z_1/2 {mass_height(0.5, 0, z, own):.3f} kpc here, {z_half_stored:.3f} kpc stored")
    shares = np.linspace(0, 0.3, 61)
    q_match = float(np.interp(K_Z * mass_height(0.5, 0, z, own), z, own))
    heights = {q: [mass_height(q, f, z, own) for f in shares] for q in (0.9, 0.95, q_match, 0.5)}
    right.axhspan(EXTRA_ZMIN, EXTRA_ZMAX, color="0.9", lw=0, label="added extraplanar gas")
    right.plot(100 * shares, heights[0.9], color="k", lw=2, label="90% mass height")
    right.plot(100 * shares, heights[0.95], color="k", lw=2, ls="--", label="95% mass height")
    right.plot(100 * shares, heights[q_match], color="k", lw=2, ls="-.", label=f"{100 * q_match:.1f}% mass height")
    right.plot(100 * shares, K_Z * np.array(heights[0.5]), color="tab:red", lw=3, label=rf"${K_Z:g}\,z_{{1/2}}$")
    right.axhline(mass_height(0.99, 0, z, own), color="grey", ls=":", lw=1.5, label="99% of the galaxy's own gas")
    right.set_xlim(0, 30)
    right.set_ylim(0, EXTRA_ZMAX + 2)
    model, snap, sub = GALAXY
    right.set_title(rf"{model} $z = {cfg['snap_z'][snap]:g}$, subhalo {sub}")
    right.set_xlabel("added extraplanar share of the gas (%)")
    right.set_ylabel("height (kpc)")
    right.legend(frameon=False, loc="upper left", ncol=2, fontsize=13)
    for f in (0.05, 0.15, 0.25):
        print(f"added {100 * f:g}%: 90% {mass_height(0.9, f, z, own):.2f} kpc, 95% {mass_height(0.95, f, z, own):.2f} kpc, "
              f"{100 * q_match:.1f}% {mass_height(q_match, f, z, own):.2f} kpc, {K_Z:g} z_1/2 {K_Z * mass_height(0.5, f, z, own):.2f} kpc")

    args.outdir.mkdir(parents=True, exist_ok=True)
    out = args.outdir / "height_cut.pdf"
    fig.savefig(out, dpi=250)
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
