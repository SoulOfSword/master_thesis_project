"""Fall relations of the stars, the neutral gas and the baryons, against Mancera Pina et al. (2021a, b).

One mosaic per component (galaxy_sidm.viz.panel_grid, one panel per redshift of REDSHIFTS, in that order; each must
be one of config mosaic_snaps): log j against log M for the final sample
(tables.final_sample). j is the component along the disc normal (zhat) of the specific angular momentum within
the cylinder R < RADIUS (observables.angular_momentum.load_angular_momentum, from processed/angular_momentum,
scripts/data/compute_angular_momentum.py; gas: the neutral hydrogen in the height cut; stars: every height),
in the frame FRAME ('own': each component about its own centre of mass, in its own mean-velocity frame):
  stars  j_*   against M_*
  gas    j_gas against M_gas = HE_FACTOR x the neutral hydrogen (HI + H2) within RADIUS
  bar    j_bar against M_bar = M_* + M_gas (j_bar of the stars and the gas together)
M_* is MORDOR's (MASS 'mordor', all bound stars, as the TFR and BTFR) or the stellar mass within RADIUS
(MASS 'cylinder'); f_gas = M_gas / M_bar.
Galaxies with j <= 0 (counter-rotating about zhat) and final-sample galaxies missing from
processed/angular_momentum are left out and counted.

Observations: data/pavel_fall_all.csv (the sample of Mancera Pina et al. 2021b and the literature galaxies of
their Fig. 3; M_gas = 1.33 (M_HI + M_H2) there), diamonds, open where `converged` is False (left out with
INCLUDE_UNCONVERGED = False); in the z = 0 panel, or in every panel with MP21_POINTS_ALL_Z = True.

--version:
  models  an OLS fit per model (observables.scaling.fall_relation, pivot 1e10 Msun) over the mass range of its
          galaxies, printed, with MODELS_SPREAD 'band': the 16th-84th percentiles of the galaxies' residuals
          about it as a band, or 'points': the galaxies themselves (all of them, also where too few for a
          fit); MP21a's 2D relation (their Table 2: log j =
          alpha (log M - 10) + beta, without H2) with its perpendicular intrinsic scatter as a band of vertical
          half-width sigma_perp sqrt(1 + alpha^2), in every panel
  fgas    colour = f_gas (CMAP, 0 to 1, the same for the observations), marker per model; MP21b's j-M-f_gas
          plane (log j = alpha log M + beta log f_gas + gamma; their Table A.1, with H2, as the observations,
          or with MP21B_H2 = False their Table 1, without) as lines of constant f_gas (ISO_FGAS, as their
          Fig. 1), in every panel
  plane   the plane edge-on: log j against MP21b's plane at the galaxy's M and f_gas, with the 1:1 line and the
          plane's perpendicular intrinsic scatter as a band of vertical half-width
          sigma_perp sqrt(1 + alpha^2 + beta^2)

Paper style as plot_tfr.py.

Output: figures/fall/fall_<component>_<version>.pdf

Usage:
  python scripts/plots/scaling/plot_fall.py                    # model colours
  python scripts/plots/scaling/plot_fall.py --version fgas
  python scripts/plots/scaling/plot_fall.py --version plane
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))

from galaxy_sidm.io import load_config
from galaxy_sidm.mock.tables import MODELS, final_sample
from galaxy_sidm.observables.angular_momentum import load_angular_momentum
from galaxy_sidm.observables.scaling import fall_relation
from galaxy_sidm.viz import panel_grid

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

INCLUDE_UNCONVERGED = True
MP21_POINTS_ALL_Z = False
RADIUS = "R_cut" # R_95, R_cut or R_bbarolo
MASS = "mordor" # mordor or cylinder
FRAME = "own" # own or baryons
MODELS_SPREAD = "band" # band or points
REDSHIFTS = [0, 0.5, 1, 2, 3, 4]
HE_FACTOR = 1.36 # as the BTFR
MP21B_H2 = True # the planes of MP21b's Table A.1 (with H2) or Table 1 (without)
CMAP = "cool_r"
ISO_FGAS = (0.01, 0.05, 0.2, 0.4, 0.6, 0.8, 1.0)
LIMITS = {"stars": None, "gas": None, "bar": None} # ((xmin, xmax), (ymin, ymax)); None: from the data

MARKERS = {"CDM": "o", "SIDM1": "s", "vSIDM": "^"}
OBS_COLOR = "darkturquoise"
MP21A = {"stars": (0.53, 2.71, 0.15), "gas": (1.02, 3.64, 0.15), "bar": (0.60, 2.77, 0.14)} # alpha, beta, sigma_perp
MP21B = ({"stars": (0.67, 0.55, -3.57, 0.11), "gas": (0.75, -0.50, -4.46, 0.08),
          "bar": (0.72, 0.42, -4.23, 0.08)} if MP21B_H2 else
         {"stars": (0.67, 0.51, -3.62, 0.10), "gas": (0.78, -0.49, -4.64, 0.08),
          "bar": (0.73, 0.46, -4.25, 0.08)})
COMPONENTS = {"stars": ("Mstar", "jstar", r"M_\star", r"j_\star"),
              "gas": ("Mgas", "jgas", r"M_{\rm gas}", r"j_{\rm gas}"),
              "bar": ("Mbar", "jbar", r"M_{\rm bar}", r"j_{\rm bar}")}


def plane(c, logM, fgas):
    """MP21b's log j at log M and f_gas."""
    alpha, beta, gamma, _ = MP21B[c]
    return alpha * logM + beta * np.log10(fgas) + gamma


def our_galaxies(cfg):
    """{(model, z): {'logM': {c: ...}, 'logj': {c: ...}, 'fgas': ...}} of the final sample; j <= 0 as nan."""
    groups, _ = final_sample(cfg)
    snap_z = {int(k): float(v) for k, v in cfg["snap_z"].items()}
    data = {}
    for model in MODELS:
        for snap in [s for s in cfg["mosaic_snaps"] if snap_z[s] in REDSHIFTS]:
            subs = groups.get((model, snap))
            if not subs:
                continue
            t = load_angular_momentum(cfg, model, snap, subs, he_factor=HE_FACTOR, frame=FRAME)
            missing = len(set(subs) - set(t["halo_ids"].tolist()))
            i = t["ap_names"].index(RADIUS)
            m_star = t["stars_ap_M"][:, i] if MASS == "cylinder" else t["Mstar_mordor"]
            m_gas = t["gas_ap_M"][:, i]
            mass = {"stars": m_star, "gas": m_gas, "bar": m_star + m_gas}
            with np.errstate(invalid="ignore", divide="ignore"):
                logj = {c: np.log10(np.where(t[f"{c}_ap_jz"][:, i] > 0, t[f"{c}_ap_jz"][:, i], np.nan))
                        for c in COMPONENTS}
                data[(model, snap_z[snap])] = {"logM": {c: np.log10(m) for c, m in mass.items()}, "logj": logj,
                                               "fgas": m_gas / (m_star + m_gas)}
            bad = ", ".join(f"{c} {int(np.isnan(logj[c]).sum())}" for c in COMPONENTS)
            print(f"z = {snap_z[snap]:g} {model}: {len(t['halo_ids'])} galaxies; {missing} of the final sample missing "
                  f"from processed/angular_momentum; j <= 0 or undefined: {bad}")
    return data


def observations():
    """data/pavel_fall_all.csv, without the unconverged galaxies unless INCLUDE_UNCONVERGED."""
    obs = pd.read_csv(ROOT / "data" / "pavel_fall_all.csv")
    return obs if INCLUDE_UNCONVERGED else obs[obs["converged"]]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--version", choices=("models", "fgas", "plane"), default="models")
    p.add_argument("--outdir", type=Path, default=ROOT / "figures" / "fall")
    args = p.parse_args()

    if MODELS_SPREAD not in ("band", "points"):
        raise ValueError(f"MODELS_SPREAD must be 'band' or 'points', not {MODELS_SPREAD!r}")
    cfg = load_config(None)
    known = {float(v) for k, v in cfg["snap_z"].items() if int(k) in cfg["mosaic_snaps"]}
    unknown = [z for z in REDSHIFTS if z not in known]
    if unknown:
        raise ValueError(f"REDSHIFTS {unknown} are not redshifts of config mosaic_snaps {sorted(known)}")
    colors = cfg["model_colors"]
    data = our_galaxies(cfg)
    obs = observations()
    zs = list(REDSHIFTS)
    norm, cmap = Normalize(0, 1), plt.get_cmap(CMAP)
    print(f"\nobservations: {len(obs)} galaxies ({int((~obs['converged']).sum())} unconverged), "
          f"in {'every panel' if MP21_POINTS_ALL_Z else 'the z = 0 panel'}")

    for c, (mcol, jcol, mlabel, jlabel) in COMPONENTS.items():
        o = obs[[mcol, jcol, "fgas", "converged"]].dropna()
        o_logM, o_logj, o_f, o_conv = np.log10(o[mcol]), np.log10(o[jcol]), o["fgas"].to_numpy(), o["converged"].to_numpy(bool)
        if args.version == "plane":
            o_x = plane(c, o_logM, o_f)
            xs = [plane(c, d["logM"][c], d["fgas"]) for d in data.values()]
        else:
            o_x = o_logM
            xs = [d["logM"][c] for d in data.values()]
        ys = [d["logj"][c] for d in data.values()]
        ok = [np.isfinite(x) & np.isfinite(y) for x, y in zip(xs, ys)]
        x_all = np.concatenate([x[k] for x, k in zip(xs, ok)])
        y_all = np.concatenate([y[k] for y, k in zip(ys, ok)])
        if LIMITS[c]:
            xlim, ylim = LIMITS[c]
        else:
            xlim = (x_all.min() - 0.3, x_all.max() + 0.3)
            near = (o_x > xlim[0]) & (o_x < xlim[1])
            y_in = np.concatenate([y_all, o_logj[near]])
            ylim = (y_in.min() - 0.2, y_in.max() + 0.2)
            if args.version == "plane":
                xlim = ylim = (min(xlim[0], ylim[0]), max(xlim[1], ylim[1]))
        xx = np.linspace(*xlim, 50)

        fig, axes, bottom, left = panel_grid(len(zs), (16 / 3, 5), constrained_layout=True)
        print(f"\n{c}: {'slope':>6} {'log j at 1e10':>13} {'scatter':>8} {'N':>5}" if args.version == "models" else f"\n{c}")
        for ax, z in zip(axes, zs, strict=True):
            if args.version == "models":
                alpha, beta, sig = MP21A[c]
                yy = alpha * (xx - 10) + beta
                band = sig * np.sqrt(1 + alpha ** 2)
                ax.plot(xx, yy, c=OBS_COLOR, lw=2.5, ls="--", zorder=1)
                ax.fill_between(xx, yy - band, yy + band, color=OBS_COLOR, alpha=0.15, lw=0, zorder=0)
            elif args.version == "fgas":
                for f in ISO_FGAS:
                    ax.plot(xx, plane(c, xx, f), c=cmap(norm(f)), lw=2, zorder=1)
            else:
                alpha, beta, _, sig = MP21B[c]
                band = sig * np.sqrt(1 + alpha ** 2 + beta ** 2)
                ax.plot(xx, xx, c=OBS_COLOR, lw=2.5, ls="--", zorder=1)
                ax.fill_between(xx, xx - band, xx + band, color=OBS_COLOR, alpha=0.15, lw=0, zorder=0)

            if z == 0 or MP21_POINTS_ALL_Z:
                for conv in (True, False):
                    k = o_conv == conv
                    face = cmap(norm(o_f[k])) if args.version == "fgas" else OBS_COLOR
                    if conv:
                        ax.scatter(o_x[k], o_logj[k], s=40, c=face, marker="D", edgecolors="k", lw=1, zorder=4,
                                   rasterized=True)
                    else:
                        ax.scatter(o_x[k], o_logj[k], s=40, facecolors="none", edgecolors=face, marker="D", lw=1.5,
                                   zorder=4, rasterized=True)

            for model in MODELS:
                d = data.get((model, z))
                if d is None:
                    continue
                x = plane(c, d["logM"][c], d["fgas"]) if args.version == "plane" else d["logM"][c]
                y = d["logj"][c]
                k = np.isfinite(x) & np.isfinite(y)
                if args.version == "models":
                    if MODELS_SPREAD == "points":
                        ax.scatter(x[k], y[k], s=30, c=colors[model], marker=MARKERS[model], lw=0, alpha=0.55,
                                   zorder=2, rasterized=True)
                    if k.sum() < 5:
                        print(f"z = {z:g} {model:6s} no fit: {k.sum()} galaxies")
                        continue
                    fit = fall_relation(10 ** x[k], 10 ** y[k])
                    xm = np.linspace(x[k].min(), x[k].max(), 20)
                    line = fit.slope * (xm - 10) + fit.intercept
                    ax.plot(xm, line, c=colors[model], lw=2.8, zorder=3)
                    p16, p84 = np.percentile(y[k] - (fit.slope * (x[k] - 10) + fit.intercept), [16, 84])
                    if MODELS_SPREAD == "band":
                        ax.fill_between(xm, line + p16, line + p84, color=colors[model], alpha=0.15, lw=0, zorder=2)
                    print(f"z = {z:g} {model:6s} {fit.slope:6.2f} {fit.intercept:13.2f} {fit.scatter:8.3f} {k.sum():5d}"
                          f"   residuals 16-84: [{p16:+.3f}, {p84:+.3f}]")
                    continue
                if args.version == "fgas":
                    ax.scatter(x[k], y[k], s=30, c=d["fgas"][k], cmap=cmap, norm=norm, marker=MARKERS[model],
                               lw=0, alpha=0.8, zorder=3, rasterized=True)
                else:
                    ax.scatter(x[k], y[k], s=30, c=colors[model], marker=MARKERS[model], lw=0, alpha=0.55,
                               zorder=3, rasterized=True)
                print(f"z = {z:g} {model:6s} N = {k.sum()}")
            ax.set_title(rf"$z = {z:g}$")
        axes[0].set_xlim(*xlim)
        axes[0].set_ylim(*ylim)

        for ax in bottom:
            ax.set_xlabel(rf"$\log_{{10}}\,{jlabel}^{{\rm MP21b}}({mlabel}, f_{{\rm gas}})\ \,[{{\rm kpc\,km\,s^{{-1}}}}]$"
                          if args.version == "plane" else rf"$\log_{{10}}\,{mlabel}\ \,[M_\odot]$")
        for ax in left:
            ax.set_ylabel(rf"$\log_{{10}}\,{jlabel}\ \,[{{\rm kpc\,km\,s^{{-1}}}}]$")

        model_color = {m: ("0.35" if args.version == "fgas" else colors[m]) for m in MODELS}
        handles = [Line2D([], [], c=colors[m], lw=2.8) if args.version == "models" else
                   Line2D([], [], ls="none", marker=MARKERS[m], color=model_color[m], markersize=8) for m in MODELS]
        names = list(MODELS)
        obs_face = "0.6" if args.version == "fgas" else OBS_COLOR
        handles.append(Line2D([], [], ls="none", marker="D", markerfacecolor=obs_face, markeredgecolor="k", markersize=7))
        names.append("MP21 (z = 0)")
        if INCLUDE_UNCONVERGED:
            handles.append(Line2D([], [], ls="none", marker="D", markerfacecolor="none", markeredgecolor=obs_face,
                                  markersize=7, mew=1.5))
            names.append(r"MP21, $j$ not converged")
        if args.version == "models":
            handles.append(Line2D([], [], c=OBS_COLOR, lw=2.5, ls="--"))
            names.append("MP21a relation")
        elif args.version == "fgas":
            handles.append(Line2D([], [], c="0.35", lw=2))
            names.append(r"MP21b, constant $f_{\rm gas}$")
        else:
            handles.append(Line2D([], [], c=OBS_COLOR, lw=2.5, ls="--"))
            names.append("1:1")
        axes[-1].legend(handles, names, frameon=False, handletextpad=0.2, loc="lower right", fontsize=12)
        if args.version == "fgas":
            fig.colorbar(ScalarMappable(norm, cmap), ax=axes, label=r"$f_{\rm gas}$", pad=0.01)

        args.outdir.mkdir(parents=True, exist_ok=True)
        out = args.outdir / f"fall_{c}_{args.version}.pdf"
        fig.savefig(out, dpi=250)
        plt.close(fig)
        print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
