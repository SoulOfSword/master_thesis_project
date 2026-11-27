"""TEST ONLY: spherical circular-velocity diagnostics of central galaxies, as Santos-Santos et al. (2020) compute them.

Not part of the main analysis, whose circular velocities are the disc-midplane curves of compute_vcirc.py
(processed/vcirc); this writes to its own directory and changes nothing else.

Per galaxy, from its SUBFIND-bound particles (data.potential.load_subhalo_particles, centred on SubhaloPos; dark
matter, stars, wind particles, gas, black holes), sorted by radius r:
  V_c(r)    sqrt(G M(<r) / r), M(<r) of all particles; V_bar(r) of stars, wind, gas and black holes
  V_max     the largest V_c at the particle radii beyond the dark-matter softening (the spline support
            data.potential.h_collisionless; inside it the force is softened and a massive particle at the centre,
            e.g. the black hole at SubhaloPos, gives a spurious G M / r spike), reached at R_max
  r_fid     2 (V_max / 70 km/s) kpc; V_fid = V_c(r_fid), V_bar_fid = V_bar(r_fid) (masses of the particles with r < r_fid)
  eta_rot   V_fid / V_max;  eta_bar = (V_bar_fid / V_fid)^2
Convergence (Power et al. 2003, eq. 20; Ludlow et al. 2019, eq. 14):
  kappa(r) = sqrt(200) / 8 * N / ln N * (rho_mean / rho_crit(z))^(-1/2), N the particles within r and rho_mean their
  mean density within r, for the dark-matter particles ('dm') and for all particles ('all'), at the radii of those
  particles; r_conv(kappa_0) = the smallest radius beyond which kappa >= kappa_0 at every particle radius, for
  kappa_0 in KAPPAS (0.6: Power et al. 2003; 0.177: Ludlow et al. 2019).

Output, one file per (model, snap): <outdir>/vcirc_spherical_<model>_<snap:03d>.hdf5
    halo_ids, M_star (bound stars, no wind; Msun), Vmax_catalogue (SubhaloVmax, km/s, a check of V_max)
    V_max, R_max, r_fid, V_fid, V_bar_fid, eta_rot, eta_bar      km/s, physical kpc
    n_dm_fid, n_all_fid, kappa_fid_dm, kappa_fid_all             within r_fid
    r_conv_<dm|all>_<kappa_0>                                    physical kpc (inf if kappa < kappa_0 at the outermost particle)
attrs metadata: model, snap, redshift, galaxies_file; variants: kappas

Usage:
    python scripts/data/compute_vcirc_spherical.py --galaxies list.txt --outdir /path/to/dir --ncpu 16
"""

import argparse
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import illustris_python as il

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from galaxy_sidm.data.aida_tng import base_path
from galaxy_sidm.data.potential import COMPONENTS, h_collisionless, load_subhalo_particles, read_softening
from galaxy_sidm.io import load_config, read_galaxy_list, save_flat
from galaxy_sidm.observables.vcirc import G_AREPO

KAPPAS = (0.6, 0.177)
BARYONS = ("stars", "wind", "gas", "bh")


def kappa_p03(r, m, rho_crit):
    """kappa of Power et al. (2003) eq. 20 at the sorted radii r of particles of masses m (nan where N < 2)."""
    n = np.arange(1, len(r) + 1)
    rho = np.cumsum(m) / (4 / 3 * np.pi * r ** 3)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(n >= 2, np.sqrt(200) / 8 * n / np.log(n) * (rho / rho_crit) ** -0.5, np.nan)


def r_conv(r, kappa, kappa_0):
    """Smallest radius beyond which kappa >= kappa_0 at every particle radius (inf if not at the outermost one)."""
    bad = np.flatnonzero(~(kappa >= kappa_0))
    if len(bad) == 0:
        return float(r[0])
    return float(r[bad[-1] + 1]) if bad[-1] + 1 < len(r) else np.inf


def one_galaxy(task):
    """Diagnostics of one galaxy as a dict (with 'error' set if it failed)."""
    base, snap, sub, soft, rho_crit = task
    try:
        p = load_subhalo_particles(base, snap, sub, soft)
        order = np.argsort(np.linalg.norm(p["xyz"], axis=1))
        r, m, comp = np.linalg.norm(p["xyz"], axis=1)[order], p["mass"][order], p["comp"][order]
        r = np.maximum(r, 1e-6)
        baryon = np.isin(comp, [COMPONENTS.index(c) for c in BARYONS])
        dm = comp == COMPONENTS.index("dm")
        vc = np.sqrt(G_AREPO * np.cumsum(m) / r)
        outside = np.flatnonzero(r >= h_collisionless(soft, 1))
        if len(outside) == 0:
            raise ValueError("no particle beyond the dark-matter softening")
        k = int(outside[np.argmax(vc[outside])])
        V_max, R_max = float(vc[k]), float(r[k])
        r_fid = 2 * V_max / 70
        inside = r < r_fid
        V_fid = np.sqrt(G_AREPO * m[inside].sum() / r_fid)
        V_bar_fid = np.sqrt(G_AREPO * m[inside & baryon].sum() / r_fid)
        out = dict(sub=sub, error=None, M_star=float(m[comp == COMPONENTS.index("stars")].sum()),
                   V_max=V_max, R_max=R_max, r_fid=r_fid, V_fid=V_fid, V_bar_fid=V_bar_fid,
                   eta_rot=V_fid / V_max, eta_bar=(V_bar_fid / V_fid) ** 2,
                   n_dm_fid=int((inside & dm).sum()), n_all_fid=int(inside.sum()))
        for name, sel in (("dm", dm), ("all", np.ones(len(r), bool))):
            kap = kappa_p03(r[sel], m[sel], rho_crit)
            n_fid = int((r[sel] < r_fid).sum())
            out[f"kappa_fid_{name}"] = float(kap[n_fid - 1]) if n_fid >= 2 else np.nan
            for k0 in KAPPAS:
                out[f"r_conv_{name}_{k0:g}"] = r_conv(r[sel], kap, k0)
        return out
    except Exception as e:
        return dict(sub=sub, error=f"{type(e).__name__}: {e}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", type=Path, default=None)
    p.add_argument("--galaxies", type=Path, required=True, help='text file with one "model snap subID" per line')
    p.add_argument("--outdir", type=Path, required=True)
    p.add_argument("--ncpu", type=int, default=1, help="galaxies processed in parallel")
    args = p.parse_args()

    cfg = load_config(args.config)
    h, Om, OL = (float(cfg["cosmology"][k]) for k in ("h", "Omega_m", "Omega_L"))
    if args.outdir.resolve() == (Path(cfg["paths"]["scratch_processed"]) / "vcirc").resolve():
        raise ValueError("--outdir must not be processed/vcirc (the main analysis' curves)")
    groups = read_galaxy_list(args.galaxies)
    print(f"[compute_vcirc_spherical] {sum(map(len, groups.values()))} galaxies: {args.galaxies}", flush=True)

    scalars = ["M_star", "V_max", "R_max", "r_fid", "V_fid", "V_bar_fid", "eta_rot", "eta_bar", "n_dm_fid", "n_all_fid",
               "kappa_fid_dm", "kappa_fid_all"] + [f"r_conv_{n}_{k:g}" for n in ("dm", "all") for k in KAPPAS]
    for (model, snap), subs in sorted(groups.items()):
        base = base_path(cfg, model)
        soft = read_softening(base, snap)
        if abs(soft["hubble"] - h) > 1e-6:
            raise ValueError(f"{model} snap {snap}: HubbleParam {soft['hubble']} in the snapshot, h = {h} in the config")
        z = soft["redshift"]
        H = 0.1 * h * np.sqrt(Om * (1 + z) ** 3 + OL)                                  # km/s/kpc
        rho_crit = 3 * H ** 2 / (8 * np.pi * G_AREPO)                                  # Msun/kpc^3
        vmax_cat = il.groupcat.loadSubhalos(base, snap, fields=["SubhaloVmax"])
        print(f"[compute_vcirc_spherical] {model} snap {snap} (z = {z:.3f}): {len(subs)} galaxies", flush=True)
        with Pool(args.ncpu) as pool:
            results = pool.map(one_galaxy, [(base, snap, s, soft, rho_crit) for s in subs], chunksize=1)
        for r in results:
            if r["error"]:
                print(f"[compute_vcirc_spherical] {model} snap {snap} sub {r['sub']} FAILED: {r['error']}", flush=True)
        ok = [r for r in results if r["error"] is None]
        if not ok:
            continue
        ids = np.array([r["sub"] for r in ok], dtype=np.int64)
        arrays = {"halo_ids": ids, "Vmax_catalogue": np.asarray(vmax_cat, float)[ids]}
        arrays.update({k: np.array([r[k] for r in ok]) for k in scalars})
        out = args.outdir / f"vcirc_spherical_{model}_{snap:03d}.hdf5"
        save_flat(out, arrays, metadata={"model": model, "snap": snap, "redshift": z, "galaxies_file": str(args.galaxies)},
                  variants={"kappas": list(KAPPAS)})
        print(f"[compute_vcirc_spherical] wrote {out}  ({len(ok)} galaxies, {len(results) - len(ok)} failed)", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
