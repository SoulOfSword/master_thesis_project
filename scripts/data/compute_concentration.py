"""Einasto fits and concentrations of the dark matter of the final sample's haloes (Despali et al. 2026's recipe).

For every galaxy of the final sample (mock.tables.final_sample, built at run time), the density of its SUBFIND-bound
dark matter around SubhaloPos (data.potential.load_subhalo_particles) in N_SHELLS log-spaced spherical shells from
R_MIN to R200c (the halo's M200c and R200c from the MORDOR sample, physical kpc), fitted with an Einasto profile with
free alpha (models.profiles.fit_einasto, least squares on log density) over the shells whose centre (geometric mean of
the edges) lies between 3 epsilon_DM (cfg softening three_eps_kpc, at every redshift) and R200c.
Concentration c200 = R200c / r_-2.

Output, one file per (model, snap): <scratch_processed>/concentration/concentration_<model>_<snap:03d>.hdf5
    halo_ids
    M200c                  Msun (MORDOR sample: the catalogue's Group_M_Crit200, all particles)
    R200c                  physical kpc
    r_edges                (n_gal, N_SHELLS + 1) kpc
    rho_dm                 (n_gal, N_SHELLS) Msun/kpc^3
    rho_m2, r_m2, alpha    Einasto parameters, Msun/kpc^3, kpc
    c200, chi2, n_fit, success
    n_dm_r200              bound dark-matter particles within R200c
attrs metadata: model, snap, redshift, sample; variants: r_min_kpc, n_shells, r_fit_min_kpc

Usage:
    python scripts/data/compute_concentration.py --ncpu 16
"""

import argparse
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from galaxy_sidm.io import load_config, load_flat, save_flat
from galaxy_sidm.data.aida_tng import base_path
from galaxy_sidm.data.potential import COMPONENTS, load_subhalo_particles, read_softening
from galaxy_sidm.mock.tables import final_sample
from galaxy_sidm.models.profiles import fit_einasto

R_MIN, N_SHELLS = 0.4, 40
FIT_KEYS = ("rho_m2", "r_m2", "alpha", "chi2", "n_fit", "success")


def one_galaxy(task):
    """Profile and Einasto fit of one halo as a dict (with 'error' set if it failed)."""
    base, snap, sub, soft, R200, r_fit_min = task
    try:
        p = load_subhalo_particles(base, snap, sub, soft)
        dm = p["comp"] == COMPONENTS.index("dm")
        r = np.linalg.norm(p["xyz"][dm], axis=1)
        edges = np.logspace(np.log10(R_MIN), np.log10(R200), N_SHELLS + 1)
        mass, _ = np.histogram(r, bins=edges, weights=p["mass"][dm])
        rho = mass / (4 / 3 * np.pi * (edges[1:] ** 3 - edges[:-1] ** 3))
        fit = fit_einasto(np.sqrt(edges[1:] * edges[:-1]), rho, r_fit_min, R200)
        return dict(sub=sub, error=None, r_edges=edges, rho_dm=rho, n_dm_r200=int((r < R200).sum()),
                    c200=R200 / fit["r_m2"], **{k: fit[k] for k in FIT_KEYS})
    except Exception as e:
        return dict(sub=sub, error=f"{type(e).__name__}: {e}")


def main():
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", type=Path, default=None)
    p.add_argument("--ncpu", type=int, default=1, help="galaxies processed in parallel")
    p.add_argument("--outdir", type=Path, default=None,
                   help="default: <scratch_processed>/concentration")
    args = p.parse_args()

    cfg = load_config(args.config)
    h = float(cfg["cosmology"]["h"])
    r_fit_min = float(cfg["softening"]["three_eps_kpc"])
    outdir = args.outdir or Path(cfg["paths"]["scratch_processed"]) / "concentration"
    mordor = Path(cfg["paths"]["scratch_mordor"]) / "samples"
    snap_z = {int(k): float(v) for k, v in cfg["snap_z"].items()}

    groups, line = final_sample(cfg)
    print(f"[compute_concentration] {sum(map(len, groups.values()))} galaxies: final sample ({line})", flush=True)
    for (model, snap), subs in sorted(groups.items()):
        if not subs:
            continue
        base = base_path(cfg, model)
        soft = read_softening(base, snap)
        if abs(soft["hubble"] - h) > 1e-6:
            raise ValueError(f"{model} snap {snap}: HubbleParam {soft['hubble']} in the snapshot, h = {h} in the config")
        m, _ = load_flat(mordor / f"mordor_sample_{model}_{snap:03d}.hdf5")
        row = {int(s): i for i, s in enumerate(m["halo_ids"])}
        M200 = {s: float(m["M200c"][row[s]]) for s in subs}
        R200 = {s: float(m["R200c"][row[s]]) * soft["a"] for s in subs}   # comoving -> physical kpc
        print(f"[compute_concentration] {model} snap {snap}: {len(subs)} galaxies", flush=True)
        with Pool(args.ncpu) as pool:
            results = pool.map(one_galaxy, [(base, snap, s, soft, R200[s], r_fit_min) for s in subs], chunksize=1)
        for r in results:
            if r["error"]:
                print(f"[compute_concentration] {model} snap {snap} sub {r['sub']} FAILED: {r['error']}", flush=True)
            elif not r["success"]:
                print(f"[compute_concentration] {model} snap {snap} sub {r['sub']}: Einasto fit failed "
                      f"({r['n_fit']} bins)", flush=True)
        ok = [r for r in results if r["error"] is None]
        if not ok:
            continue
        arrays = {"halo_ids": np.array([r["sub"] for r in ok], dtype=np.int64),
                  "M200c": np.array([M200[r["sub"]] for r in ok]), "R200c": np.array([R200[r["sub"]] for r in ok])}
        arrays.update({k: np.array([r[k] for r in ok]) for k in ("r_edges", "rho_dm", "c200", "n_dm_r200") + FIT_KEYS})
        out = outdir / f"concentration_{model}_{snap:03d}.hdf5"
        save_flat(out, arrays, metadata={"model": model, "snap": snap, "redshift": snap_z[snap], "sample": line},
                  variants={"r_min_kpc": R_MIN, "n_shells": N_SHELLS, "r_fit_min_kpc": r_fit_min})
        print(f"[compute_concentration] wrote {out}  ({len(ok)} galaxies, {len(results) - len(ok)} failed)", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
