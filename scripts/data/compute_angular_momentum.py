"""Cumulative angular-momentum moments of the stars and the neutral gas of the MORDOR discs.

Per galaxy (mock.load_galaxy_gas: positions about SubhaloPos, velocities relative to SubhaloVel), about the disc
plane and cut of processed/gas_kinematics (zhat, z_cut, R_cut, R_95; the plane and cut of the mock cubes):
  gas    neutral hydrogen (mH_neutral_g, HI + H2) with |z| < z_cut
  stars  star particles (no wind particles), at any height
the moments M, S_x, S_v, S_L (observables.angular_momentum.cumulative_moments) of the particles with cylindrical
radius R below
  - each radius of a grid: GRID_N radii from GRID_MAX R_cut / GRID_N to GRID_MAX R_cut
  - R_95, R_cut (the R_99 of the layer) and R_bbarolo, the outer edge of the outermost ring of the final BBarolo
    fit at the cube distance (info.json, as compute_gas_masses.py; nan without a fit, bbarolo_rc != 0)
The angular momentum in any frame follows from them (observables.angular_momentum.angular_momentum). The gas
within R_cut is the gas of the cut (gas_kinematics M_cut).

Galaxies: the mock manifest (<martini>/manifest.txt, all MORDOR discs) or --galaxies; a galaxy without a
gas_kinematics entry fails.

Output, one file per (model, snap): <scratch_processed>/angular_momentum/angular_momentum_<model>_<snap:03d>.hdf5
    halo_ids
    zhat                          (n_gal, 3) disc normal of gas_kinematics
    R_half_star, R_95, R_cut, z_cut, R_bbarolo     kpc
    M_star_bound                  all bound star particles, Msun
    grid_x                        (GRID_N,) grid radii in units of R_cut
    prof_<c>_M                    (n_gal, GRID_N) Msun, c = stars or gas
    prof_<c>_Sx, _Sv, _SL         (n_gal, GRID_N, 3) Msun kpc, Msun km/s, Msun kpc km/s
    ap_<c>_M, _Sx, _Sv, _SL       the same within the radii of ap_names (R_95, R_cut, R_bbarolo): (n_gal, 3[, 3])
attrs metadata: model, snap, redshift, galaxies_file, ap_names; variants: grid_n, grid_max

Usage:
    python scripts/data/compute_angular_momentum.py --ncpu 16                      # the manifest
    python scripts/data/compute_angular_momentum.py --galaxies test.txt --ncpu 4   # a list of galaxies
"""

import argparse
import json
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import astropy.units as U

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from galaxy_sidm.data.aida_tng import base_path
from galaxy_sidm.io import load_config, load_flat, read_galaxy_list, save_flat
from galaxy_sidm.mock import CubeParams, disc_coords, load_galaxy_gas
from galaxy_sidm.observables.angular_momentum import cumulative_moments

GRID_N, GRID_MAX = 200, 2.0
AP_NAMES = ("R_95", "R_cut", "R_bbarolo")
MOMENTS = ("M", "Sx", "Sv", "SL")
COMPONENTS = ("stars", "gas")


def bbarolo_radius(info_json):
    """Outer edge (kpc) of the outermost ring of the final BBarolo fit at the cube distance; nan without a fit."""
    if not info_json.exists():
        return float("nan")
    info = json.loads(info_json.read_text())
    if info.get("bbarolo_rc") != 0 or not info.get("rings_arcsec"):
        return float("nan")
    ring_out = info["rings_arcsec"][-1] + info["ring_width_arcsec"] / 2
    return float(np.radians(ring_out / 3600) * CubeParams().distance.to_value(U.kpc))


def one_galaxy(task):
    """Moments of one galaxy as a dict (with 'error' set if it failed)."""
    model, snap, sub, base, h, kin, info_json = task
    try:
        zhat, z_cut, R_cut = kin["zhat"], kin["z_cut"], kin["R_cut"]
        R_bb = bbarolo_radius(info_json)
        radii = R_cut * GRID_MAX * np.arange(1, GRID_N + 1) / GRID_N
        ap = np.array([kin["R_95"], R_cut, R_bb])
        gas = load_galaxy_gas(base, snap, sub, h=h, radius_kpc=1.001 * np.hypot(GRID_MAX * R_cut, z_cut))

        x_g = gas.xyz_g.to_value(U.kpc)
        z_g, R_g = disc_coords(x_g, zhat)
        layer = np.abs(z_g) < z_cut
        star = gas.is_star_s
        x_s = gas.xyz_s.to_value(U.kpc)[star]
        sets = {"gas": (x_g[layer], gas.vxyz_g.to_value(U.km / U.s)[layer],
                        gas.mH_neutral_g.to_value(U.Msun)[layer], R_g[layer]),
                "stars": (x_s, gas.vxyz_s.to_value(U.km / U.s)[star], gas.m_s.to_value(U.Msun)[star],
                          disc_coords(x_s, zhat)[1])}
        out = dict(sub=sub, redshift=gas.redshift, error=None, zhat=zhat, R_half_star=kin["R_half_star"],
                   R_95=kin["R_95"], R_cut=R_cut, z_cut=z_cut, R_bbarolo=R_bb,
                   M_star_bound=sets["stars"][2].sum())
        for c, (x, v, m, R) in sets.items():
            for name, mom in zip(MOMENTS, cumulative_moments(x, v, m, R, radii)):
                out[f"prof_{c}_{name}"] = mom
            for name, mom in zip(MOMENTS, cumulative_moments(x, v, m, R, np.nan_to_num(ap, nan=0.0))):
                mom[~np.isfinite(ap)] = np.nan
                out[f"ap_{c}_{name}"] = mom
        return out
    except Exception as e:
        return dict(sub=sub, error=f"{type(e).__name__}: {e}")


def main():
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", type=Path, default=None)
    p.add_argument("--galaxies", type=Path, default=None,
                   help='text file with one "model snap subID" per line '
                        "(default: the mock manifest, <martini>/manifest.txt)")
    p.add_argument("--ncpu", type=int, default=1, help="galaxies processed in parallel")
    p.add_argument("--outdir", type=Path, default=None,
                   help="default: <scratch_processed>/angular_momentum")
    args = p.parse_args()

    cfg = load_config(args.config)
    h = float(cfg["cosmology"]["h"])
    snap_z = {int(k): float(v) for k, v in cfg["snap_z"].items()}
    processed = Path(cfg["paths"]["scratch_processed"])
    martini = processed.parent / "martini"
    outdir = args.outdir or processed / "angular_momentum"
    galaxies = args.galaxies or martini / "manifest.txt"
    groups = read_galaxy_list(galaxies)
    print(f"[compute_angular_momentum] {sum(map(len, groups.values()))} galaxies: {galaxies}", flush=True)

    scalars = ["zhat", "R_half_star", "R_95", "R_cut", "z_cut", "R_bbarolo", "M_star_bound"]
    stacked = [f"{kind}_{c}_{name}" for kind in ("prof", "ap") for c in COMPONENTS for name in MOMENTS]
    for (model, snap), subs in sorted(groups.items()):
        a, _ = load_flat(processed / "gas_kinematics" / f"gas_kinematics_{model}_{snap:03d}.hdf5")
        row = {int(s): i for i, s in enumerate(a["halo_ids"])}
        for s in subs:
            if s not in row:
                print(f"[compute_angular_momentum] {model} snap {snap} sub {s} FAILED: no gas_kinematics entry",
                      flush=True)
        base = base_path(cfg, model)
        zkey = f"z{snap_z[snap]:g}"
        tasks = [(model, snap, s, base, h,
                  {k: a[k][row[s]] for k in ("zhat", "z_cut", "R_cut", "R_95", "R_half_star")},
                  martini / zkey / model / f"gal_{s:06d}" / "info.json")
                 for s in subs if s in row]
        print(f"[compute_angular_momentum] {model} snap {snap}: {len(tasks)} galaxies", flush=True)
        with Pool(args.ncpu) as pool:
            results = pool.map(one_galaxy, tasks, chunksize=1)
        for r in results:
            if r["error"]:
                print(f"[compute_angular_momentum] {model} snap {snap} sub {r['sub']} FAILED: {r['error']}",
                      flush=True)
        ok = [r for r in results if r["error"] is None]
        if not ok:
            continue

        arrays = {"halo_ids": np.array([r["sub"] for r in ok], dtype=np.int64),
                  "grid_x": GRID_MAX * np.arange(1, GRID_N + 1) / GRID_N}
        arrays.update({k: np.array([r[k] for r in ok]) for k in scalars + stacked})
        metadata = {"model": model, "snap": snap, "redshift": ok[0]["redshift"],
                    "galaxies_file": str(galaxies), "ap_names": list(AP_NAMES)}
        out = outdir / f"angular_momentum_{model}_{snap:03d}.hdf5"
        save_flat(out, arrays, metadata=metadata, variants={"grid_n": GRID_N, "grid_max": GRID_MAX})
        print(f"[compute_angular_momentum] wrote {out}  ({len(ok)} galaxies, "
              f"{len(results) - len(ok)} failed)", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
