"""Galaxies in the eta_bar - eta_rot plane (Santos-Santos et al. 2020, MNRAS 495, 58).

From the direct-method circular-velocity curves of scripts/data/compute_vcirc.py
(processed/vcirc: v_circ^2 of every component on 100 log radii, 0.1-50 kpc):
    v_max   the largest v_circ of the curve
    r_fid   2 (v_max / 70 km/s) kpc
    eta_rot v_circ(r_fid) / v_max
    eta_bar v_bar^2(r_fid) / v_circ^2(r_fid), the baryons' share of the gravitational
            acceleration at r_fid; v_bar^2 is the sum of the stars, gas, wind and
            black-hole terms (everything but dark matter)
Values at r_fid are interpolated linearly in radius (mock.tables.vcirc_at). The galaxies
are those of the final sample (mock.tables.final_sample, built at run time: MORDOR discs whose
neutral gas passes mock.tables.DISC_RULE) with a successful final BBarolo fit (info.json
bbarolo_rc == 0; the others are counted in the printout) whose
rotation curve has a flat part, by the rule of plot_tfr.py (mock.tables.flat_rings: SPARC_mod at
--flat-tol, else SPARC_mod at --retry-tol, else SPARC at --flat-tol). Galaxies whose v_max
is at the last radius of the curve, so that the true maximum may lie further out, are
counted in the printout.

One panel per redshift (in the order of REDSHIFTS, left to right and top to bottom, two
rows) with all three models: for each model an X at the median eta_bar and the median
eta_rot, and the lines that enclose the fractions LEVELS of its galaxies (68% solid, 95%
dashed). These are contours of a Gaussian KDE (scipy.stats.gaussian_kde, Scott's bandwidth)
in (log10 eta_bar, eta_rot), mirrored at eta_rot = 1 (eta_rot <= 1 by definition, so no
density is left above it), at the KDE density of the galaxies themselves at the 1 - p
quantile. A model with fewer than N_MIN galaxies in a panel is drawn as points, without
contours, and printed. Galaxies with non-finite or non-positive eta_bar or non-finite
eta_rot are left out and counted in the printout.

Observations: data/MP26_eta_data.dat (Mancera Pina et al. 2026, their own values, not digitised), the
galaxies of their Fig. 5 (fig5 = 1) whose log M_star lies within the range of MORDOR's log M_star of the
galaxies drawn here at z = 0 (their dwarfs left out), filled turquoise diamonds in every panel; those below that
range but within MP26_NEAR_SIGMA times their upper log M_star error of it, open diamonds. The drawn galaxies are
printed with log M_star, eta_bar, eta_rot and V_fid, and the dropped ones by name. Error bars: their 16th-84th
percentiles of eta_bar and eta_rot (the errors of their Fig. 5), from 2000 Monte Carlo draws of the rotation curve
that keep the r_fid(V_max) covariance, with the baryonic mass model held fixed: the eta_bar errors leave out the
uncertainty of the mass model (stellar mass-to-light ratio, distance).

Simulations from the literature: the NIHAO galaxies of Santos-Santos et al. (2020) Fig. 7 (data/SS20_NIHAO_eta_fig7.txt,
read from the paper's vector markers; spherical V_c, z = 0, no disc selection, no masses so no mass cut), gold pentagons
in every panel of the first figure; those they show at their eta_bar floor of 0.09 (eta_bar < 0.09) as left-pointing
triangles there.

A third figure, eta_bar_eta_rot_z0_mstar.pdf: the z = 0 galaxies of the first figure (models with a z = 0 snapshot),
one panel per model side by side, as points coloured by MORDOR's log10 M_star (one colour scale for the panels), with
MP26 as in the first figure.

A second figure, vfid_vmax.pdf: V_fid = v_circ(r_fid) against V_max for the same galaxies, one
panel per redshift (two rows, galaxy_sidm.viz.panel_grid), log-log, x from the smallest to the
largest V_max and y likewise for V_fid, coloured by eta_rot (magma, one scale for all panels),
one marker per model (MARKERS), with the 1:1 line dotted grey.

Paper style as plot_tfr.py.

Usage:
  python scripts/plots/scaling/plot_eta.py
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize
from matplotlib.lines import Line2D
from matplotlib.ticker import LogLocator, NullFormatter, ScalarFormatter
import pandas as pd
from contourpy import contour_generator
from scipy.stats import gaussian_kde

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))

from galaxy_sidm.io import load_config, load_flat
from galaxy_sidm.mock.barolo import rings_file
from galaxy_sidm.mock.tables import MODELS, final_sample, flat_rings, vcirc_at
from galaxy_sidm.viz import legend_entries, panel_grid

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
    "legend.fontsize": 12,
    "xtick.direction": "in", "ytick.direction": "in",
    "xtick.top": True, "ytick.right": True,
    "xtick.major.size": 5.5, "ytick.major.size": 5.5,
})

REDSHIFTS = (0, 0.5, 1, 2, 3, 4)
BARYONS = ("stars", "gas", "wind", "bh")
LEVELS = (0.68, 0.95)
N_MIN = 10
MARKERS = {"CDM": "o", "SIDM1": "s", "vSIDM": "^"}
MP26_NEAR_SIGMA = 2
FLAT_TOL, RETRY_TOL = 0.05, 0.10
NIHAO = np.loadtxt(ROOT / "data" / "SS20_NIHAO_eta_fig7.txt")
NIHAO_FLOOR = 0.09

MP26_COLUMNS = ["galaxy"] + [f"{q}{e}" for q in ("logMstar", "logMbar", "V_max", "V_fid", "V_bar_fid", "eta_rot", "eta_bar")
                              for e in ("", "_elo", "_ehi")] + ["fig5"]
mp26 = pd.read_csv(ROOT / "data" / "MP26_eta_data.dat", sep=r"\s+", comment="#", header=None, names=MP26_COLUMNS)
mp26 = mp26[mp26["fig5"] == 1]

def mp26_selection(lo, hi):
    """Masks of mp26: log M_star within [lo, hi] (filled), below lo within MP26_NEAR_SIGMA times the upper log M_star
    error (open), and the rest (dropped)."""
    in_range = mp26["logMstar"].between(lo, hi)
    near = (mp26["logMstar"] < lo) & (mp26["logMstar"] + MP26_NEAR_SIGMA * mp26["logMstar_ehi"] >= lo)
    return in_range, near, ~in_range & ~near


def draw_mp26(ax, in_range, near):
    """The MP26 galaxies of the masks on ax: filled diamonds (in_range) and open ones (near), with their
    16th-84th percentile errors of eta_bar and eta_rot behind them."""
    drawn = mp26[in_range | near]
    ax.errorbar(drawn["eta_bar"], drawn["eta_rot"], xerr=drawn[["eta_bar_elo", "eta_bar_ehi"]].T.to_numpy(),
                yerr=drawn[["eta_rot_elo", "eta_rot_ehi"]].T.to_numpy(), fmt="none", ecolor="darkturquoise",
                elinewidth=1, capsize=3, capthick=1, zorder=0)
    ax.scatter(mp26["eta_bar"][in_range], mp26["eta_rot"][in_range], s=40, c="darkturquoise", lw=1, edgecolors="k",
               rasterized=True, marker="D", label="MP+26 (z=0)")
    ax.scatter(mp26["eta_bar"][near], mp26["eta_rot"][near], s=40, facecolors="none", edgecolors="darkturquoise",
               lw=1.5, rasterized=True, marker="D", label=r"MP+26, $\Delta \log M_\star < 2\sigma$")


def etas(a, i):
    """(eta_rot, eta_bar, v_max at the last radius, V_fid, V_max) of row i of a vcirc file."""
    R, v = a["R_direct"][i], a["vcirc_total"][i]
    k = int(np.nanargmax(v))
    r_fid = 2 * v[k] / 70
    v2_fid = vcirc_at(r_fid, R, a["v2_total"][i])
    v2_bar = vcirc_at(r_fid, R, sum(a[f"v2_{c}"][i] for c in BARYONS))
    return np.sqrt(v2_fid) / v[k], v2_bar / v2_fid, k == len(R) - 1, np.sqrt(v2_fid), v[k]


def draw_nihao(ax):
    """The NIHAO galaxies of Santos-Santos et al. (2020) Fig. 7 on ax: gold pentagons; those at their eta_bar floor
    (NIHAO_FLOOR, eta_bar below it) as left-pointing triangles."""
    floor = NIHAO[:, 0] <= NIHAO_FLOOR + 1e-4
    ax.scatter(NIHAO[~floor, 0], NIHAO[~floor, 1], s=25, marker="p", c="gold", edgecolors="darkgoldenrod", lw=0.6,
               rasterized=True, label="NIHAO (SS20)")
    ax.scatter(NIHAO[floor, 0], NIHAO[floor, 1], s=25, marker="<", c="gold", edgecolors="darkgoldenrod", lw=0.6,
               rasterized=True)


def drawn_galaxies(cfg, groups, model, z, flat_tol=FLAT_TOL, retry_tol=RETRY_TOL):
    """The galaxies of the first figure at (model, z): those of the final sample (groups), those of them with a
    successful final BBarolo fit, those with a flat rotation curve (flat_rings), the etas() of the latter and the mask
    of finite eta_rot and positive eta_bar: (subs, fitted, flat, eta, ok); eta and ok are None without flat galaxies."""
    snap = {float(zz): int(s) for s, zz in cfg["snap_z"].items()}[z]
    mart = Path(cfg["paths"]["scratch_processed"]).parent / "martini"
    subs = groups.get((model, snap), [])
    gal = {s: mart / f"z{z:g}" / model / f"gal_{s:06d}" for s in subs}
    fitted = [s for s in subs if json.loads((gal[s] / "info.json").read_text()).get("bbarolo_rc") == 0]
    vrot = {s: np.loadtxt(rings_file(gal[s] / "bbarolo"), usecols=2, ndmin=1) for s in fitted}
    flat = [s for s in fitted if flat_rings(vrot[s], flat_tol, retry_tol)[1] is not None]
    if not flat:
        return subs, fitted, flat, None, None
    a, _ = load_flat(Path(cfg["paths"]["scratch_processed"]) / "vcirc" / f"vcirc_{model}_{snap:03d}.hdf5")
    row_of = {int(s): i for i, s in enumerate(a["halo_ids"])}
    missing = [s for s in flat if s not in row_of]
    if missing:
        raise KeyError(f"{model} z {z:g}: no v_circ curve for {missing}")
    eta = np.array([etas(a, row_of[s]) for s in flat])
    return subs, fitted, flat, eta, np.isfinite(eta[:, 0]) & np.isfinite(eta[:, 1]) & (eta[:, 1] > 0)


def mordor_logmstar(cfg, model, snap, subs):
    """log10 of the MORDOR sample's Mstar of the galaxies subs."""
    m, _ = load_flat(Path(cfg["paths"]["scratch_mordor"]) / "samples" / f"mordor_sample_{model}_{snap:03d}.hdf5")
    mstar = dict(zip(np.asarray(m["halo_ids"], int).tolist(), np.asarray(m["Mstar"], float)))
    return np.log10([mstar[s] for s in subs])


def z0_mass_range(cfg, groups, flat_tol=FLAT_TOL, retry_tol=RETRY_TOL):
    """(lo, hi) of MORDOR's log M_star of the galaxies of the first figure at z = 0: the range for mp26_selection."""
    snap = {float(zz): int(s) for s, zz in cfg["snap_z"].items()}[0.0]
    logm = []
    for model in MODELS:
        _, _, flat, _, ok = drawn_galaxies(cfg, groups, model, 0, flat_tol, retry_tol)
        if flat:
            logm.extend(mordor_logmstar(cfg, model, snap, [s for s, k in zip(flat, ok) if k]))
    if not logm:
        raise ValueError("no galaxies drawn at z = 0: the stellar-mass range for MP26 is undefined")
    return min(logm), max(logm)


def kde_contours(x, y):
    """Lines of the Gaussian KDE of the points (x, y), mirrored at y = 1, that enclose the
    fractions LEVELS of them."""
    kde = gaussian_kde([x, y])

    def density(px, py):
        return np.where(py <= 1, kde([px, py]) + kde([px, 2 - py]), 0)

    pad = 3 * np.sqrt(np.diag(kde.covariance))
    lo, hi = np.min([x, y], axis=1) - pad, np.max([x, y], axis=1) + pad
    gx, gy = np.meshgrid(np.linspace(lo[0], hi[0], 200), np.linspace(lo[1], hi[1], 200))
    gen = contour_generator(gx, gy, density(gx.ravel(), gy.ravel()).reshape(gx.shape))
    return [[np.column_stack([line[:, 0], np.minimum(line[:, 1], 1)]) for line in gen.lines(lev)]
            for lev in np.quantile(density(x, y), 1 - np.array(LEVELS))]


def main():
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--flat-tol", type=float, default=FLAT_TOL,
                   help="Flatness tolerance of SPARC_mod and SPARC, as in plot_tfr.py (default 0.05).")
    p.add_argument("--retry-tol", type=float, default=RETRY_TOL,
                   help="SPARC_mod tolerance for discs with no flat part at --flat-tol, as in plot_tfr.py (default 0.10).")
    p.add_argument("--outdir", type=Path, default=ROOT / "figures" / "eta")
    args = p.parse_args()

    cfg = load_config(None)
    colors = cfg["model_colors"]
    snap_of = {float(z): int(s) for s, z in cfg["snap_z"].items()}
    groups, _ = final_sample(cfg)
    velocities, logm_z0, z0_points = {}, [], {}

    ncol = int(np.ceil(len(REDSHIFTS) / 2))
    fig, axes = plt.subplots(2, ncol, figsize=(4 * ncol, 8),
                             sharex=True, sharey=True, constrained_layout=True)
    for ax, z in zip(axes.flat, REDSHIFTS):
        snap = snap_of[z]
        for model in MODELS:
            subs, fitted, flat, eta, ok = drawn_galaxies(cfg, groups, model, z, args.flat_tol, args.retry_tol)
            if not flat:
                continue
            print(f"{model} z = {z:g}: {len(flat)} of {len(subs)} galaxies with a flat rotation curve "
                  f"({len(subs) - len(fitted)} without a successful final fit), "
                  f"{int(eta[:, 2].sum())} of them with v_max at the last radius")
            if not ok.all():
                print(f"{model} z = {z:g}: {int((~ok).sum())} galaxies with non-finite or non-positive eta_bar "
                      f"or non-finite eta_rot left out")
            rot, bar = eta[ok, 0], eta[ok, 1]
            if z == 0:
                lm = mordor_logmstar(cfg, model, snap, [s for s, k in zip(flat, ok) if k])
                logm_z0.extend(lm)
                z0_points[model] = (bar, rot, lm)
            velocities[(z, model)] = (eta[ok, 3], eta[ok, 4], rot)
            if len(bar) < N_MIN:
                print(f"{model} z = {z:g}: N = {len(bar)} < N_MIN = {N_MIN}, shown as points")
                ax.scatter(bar, rot, s=15, c=colors[model], lw=0, zorder=3, rasterized=True)
            else:
                for lines, ls in zip(kde_contours(np.log10(bar), rot), ("-", "--"), strict=True):
                    for line in lines:
                        ax.plot(10 ** line[:, 0], line[:, 1], c=colors[model], ls=ls, zorder=3)
            ax.scatter(np.median(bar), np.median(rot), s=250, c=colors[model], marker="X",
                       edgecolors="k", lw=1, zorder=4, label=model)
        ax.set_title(rf"$z = {z:g}$")
        ax.set_xscale("log")
        ax.xaxis.set_major_locator(LogLocator(subs=(1, 2, 5)))
        ax.xaxis.set_major_formatter(ScalarFormatter())
        ax.xaxis.set_minor_formatter(NullFormatter())
    if not logm_z0:
        raise ValueError("no galaxies drawn at z = 0: the stellar-mass range for MP26 is undefined")
    lo, hi = min(logm_z0), max(logm_z0)
    in_range, near, dropped = mp26_selection(lo, hi)
    print(f"\nMP26 (fig5 = 1), our z = 0 range log M_star = [{lo:.2f}, {hi:.2f}]: {int(in_range.sum())} inside it (filled), "
          f"{int(near.sum())} below it within {MP26_NEAR_SIGMA:g} sigma (open), {int(dropped.sum())} dropped")
    print(f"  {'galaxy':10s} {'logM*':>6} {'eta_bar':>8} {'eta_rot':>8} {'V_fid':>6}  drawn")
    for i, r in mp26[in_range | near].sort_values("logMstar").iterrows():
        print(f"  {r['galaxy']:10s} {r['logMstar']:6.2f} {r['eta_bar']:8.3f} {r['eta_rot']:8.3f} {r['V_fid']:6.1f}  "
              f"{'filled' if in_range[i] else 'open'}")
    print("  dropped: " + ", ".join(f"{g} ({m:.2f})" for g, m in zip(mp26["galaxy"][dropped], mp26["logMstar"][dropped])))
    for ax in axes.flat[:len(REDSHIFTS)]:
        # draw_nihao(ax)
        draw_mp26(ax, in_range, near)
    for ax in axes.flat[len(REDSHIFTS):]:
        ax.axis("off")
    for top, bottom in axes.T:
        ax = bottom if bottom.axison else top
        ax.set_xlabel(r"$\eta_{\rm bar}=(V_{\rm bar,fid}/V_{\rm fid})^2$")
        ax.tick_params(axis="x", which="both", labelbottom=True)
    for ax in axes[:, 0]:
        ax.set_ylabel(r"$\eta_{\rm rot}=V_{\rm fid}/V_{\rm max}$")

    axes[1, 0].legend(*legend_entries(axes.flat, MODELS), loc="lower left", frameon=False)

    args.outdir.mkdir(parents=True, exist_ok=True)
    out = args.outdir / "eta_bar_eta_rot.pdf"
    fig.savefig(out, dpi=250)
    print(f"wrote {out}")

    # v_all = np.concatenate([np.concatenate(v[:2]) for v in velocities.values()])
    v_max_all = np.concatenate([v[1] for v in velocities.values()])
    v_fid_all = np.concatenate([v[0] for v in velocities.values()])
    rot_all = np.concatenate([v[2] for v in velocities.values()])
    xlim = (0.95 * v_max_all.min(), 1.05 * v_max_all.max())
    ylim = (0.95 * v_fid_all.min(), 1.05 * v_fid_all.max())
    one_to_one = (min(xlim[0], ylim[0]), max(xlim[1], ylim[1]))
    fig, axes, bottom, left = panel_grid(len(REDSHIFTS), (4.5, 4.5), constrained_layout=True)
    for ax, z in zip(axes, REDSHIFTS, strict=True):
        ax.plot(one_to_one, one_to_one, color="grey", ls=":", lw=1.5, zorder=1)
        for model in MODELS:
            if (z, model) not in velocities:
                continue
            v_fid, v_max, rot = velocities[(z, model)]
            sc = ax.scatter(v_max, v_fid, c=rot, cmap="magma", vmin=rot_all.min(), vmax=rot_all.max(), s=15,
                            marker=MARKERS[model], lw=0, zorder=2, rasterized=True)
        ax.set_xscale("log")
        ax.set_yscale("log")
        for axis in (ax.xaxis, ax.yaxis):
            axis.set_major_locator(LogLocator(subs=(1, 2, 5)))
            axis.set_major_formatter(ScalarFormatter())
            axis.set_minor_formatter(NullFormatter())
        ax.set_xlim(xlim)
        ax.set_ylim(ylim)
        ax.set_title(rf"$z = {z:g}$")
    for ax in bottom:
        ax.set_xlabel(r"$V_{\rm max}\ [{\rm km\,s^{-1}}]$")
    for ax in left:
        ax.set_ylabel(r"$V_{\rm fid}\ [{\rm km\,s^{-1}}]$")
    axes[0].legend([Line2D([], [], ls="none", marker=MARKERS[m], color="0.4") for m in MODELS], MODELS,
                   loc="upper left", frameon=False)
    fig.colorbar(sc, ax=axes, label=r"$\eta_{\rm rot}=V_{\rm fid}/V_{\rm max}$", pad=0.02)
    out = args.outdir / "vfid_vmax.pdf"
    fig.savefig(out, dpi=250)
    print(f"wrote {out}")

    norm, cmap = Normalize(min(logm_z0), max(logm_z0)), plt.get_cmap("plasma")
    fig, axes = plt.subplots(1, len(z0_points), figsize=(5.5 * len(z0_points) + 1, 5.5), sharex=True, sharey=True,
                             constrained_layout=True, squeeze=False)
    for ax, (model, (bar, rot, lm)) in zip(axes[0], z0_points.items()):
        ax.scatter(bar, rot, s=15, c=lm, cmap=cmap, norm=norm, lw=0, zorder=2, rasterized=True)
        draw_mp26(ax, in_range, near)
        ax.set_title(rf"{model}, $z = 0$")
        ax.set_xscale("log")
        ax.xaxis.set_major_locator(LogLocator(subs=(1, 2, 5)))
        ax.xaxis.set_major_formatter(ScalarFormatter())
        ax.xaxis.set_minor_formatter(NullFormatter())
        ax.set_xlabel(r"$\eta_{\rm bar}=(V_{\rm bar,fid}/V_{\rm fid})^2$")
    axes[0, 0].set_ylabel(r"$\eta_{\rm rot}=V_{\rm fid}/V_{\rm max}$")
    axes[0, 0].legend(loc="lower left", frameon=False)
    fig.colorbar(ScalarMappable(norm, cmap), ax=axes, label=r"$\log_{10}\,M_\star\ [M_\odot]$", pad=0.02)
    out = args.outdir / "eta_bar_eta_rot_z0_mstar.pdf"
    fig.savefig(out, dpi=250)
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
