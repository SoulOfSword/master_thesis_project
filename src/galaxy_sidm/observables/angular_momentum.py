"""Angular momentum from cumulative mass moments.

The moments of a set of particles with masses m, positions x and velocities v (about any fixed origin, in any
fixed frame) are M = sum m, S_x = sum m x, S_v = sum m v and S_L = sum m x × v. The angular momentum about a
point r0 moving with velocity v0 follows from them:
    L = S_L - r0 × S_v - S_x × v0 + M r0 × v0,
and about the set's own centre of mass, moving with its mass-weighted mean velocity:
    L = S_L - S_x × S_v / M,
which does not depend on the origin or frame of the moments. Moments of disjoint sets add: those of the stars
plus those of the gas are those of the baryons.
"""

import numpy as np


def cumulative_moments(x, v, m, R, radii):
    """Moments (M, S_x, S_v, S_L) of the particles with R < each of radii, shapes (n,), (n, 3), (n, 3), (n, 3)
    for n radii; x and v (N, 3), m and R (N,)."""
    order = np.argsort(R)
    x, v, m = x[order], v[order], m[order]
    k = np.searchsorted(R[order], radii, side="left")

    def upto(a):
        return np.concatenate([np.zeros((1,) + a.shape[1:]), np.cumsum(a, axis=0)])[k]

    return upto(m), upto(m[:, None] * x), upto(m[:, None] * v), upto(m[:, None] * np.cross(x, v))


def centre_of_mass(M, S_x, S_v):
    """Centre of mass and mass-weighted mean velocity of moments (last axis 3)."""
    return S_x / M[..., None], S_v / M[..., None]


def angular_momentum(M, S_x, S_v, S_L, r0=None, v0=None):
    """Angular momentum of moments (last axis 3, leading axes broadcast): about the set's own centre of mass in
    its own mean-velocity frame if r0 and v0 are both None, else about r0 moving with v0 (None: zero)."""
    if r0 is None and v0 is None:
        return S_L - np.cross(S_x, S_v) / M[..., None]
    r0 = np.zeros(3) if r0 is None else np.asarray(r0)
    v0 = np.zeros(3) if v0 is None else np.asarray(v0)
    return S_L - np.cross(r0, S_v) - np.cross(S_x, v0) + M[..., None] * np.cross(r0, v0)


def load_angular_momentum(cfg, model, snap, subs=None, he_factor=1.36, frame="own"):
    """Specific angular momenta of one (model, snap) from processed/angular_momentum
    (scripts/data/compute_angular_momentum.py), for the galaxies in subs (None: all), as a dict of arrays:
        halo_ids, zhat, R_half_star, R_95, R_cut, z_cut, R_bbarolo, M_star_bound; Mstar_mordor, M200c (Msun) and
        R200c_ckpc (comoving kpc) of the MORDOR sample (nan if missing); grid_x and ap_names of the file
        <c>_<kind>_M      mass within each radius, Msun; c = stars, gas or bar, kind = ap (n, 3) or prof (n, G)
        <c>_<kind>_j      specific angular momentum vector, kpc km/s, (..., 3)
        <c>_<kind>_jz     its component along zhat;  <c>_<kind>_jabs  its length
    The gas (and its share of bar) counts he_factor x the neutral hydrogen. frame 'own': each set (component within
    one radius) about its own centre of mass in its own mean-velocity frame; 'baryons': about the centre of mass of
    the baryons within the same radius, in their mean-velocity frame.
    """
    from pathlib import Path
    from ..io import load_flat

    a, attrs = load_flat(Path(cfg["paths"]["scratch_processed"]) / "angular_momentum"
                         / f"angular_momentum_{model}_{snap:03d}.hdf5")
    ids = np.asarray(a["halo_ids"], np.int64)
    keep = np.ones(len(ids), bool) if subs is None else np.isin(ids, np.fromiter(subs, np.int64))
    out = {k: a[k][keep] for k in ("halo_ids", "zhat", "R_half_star", "R_95", "R_cut", "z_cut", "R_bbarolo",
                                   "M_star_bound")}
    out["grid_x"], out["ap_names"] = a["grid_x"], list(attrs["metadata"]["ap_names"])
    mordor, _ = load_flat(Path(cfg["paths"]["scratch_mordor"]) / "samples" / f"mordor_sample_{model}_{snap:03d}.hdf5")
    row = {int(s): i for i, s in enumerate(np.asarray(mordor["halo_ids"], np.int64))}
    for key, col in (("Mstar_mordor", "Mstar"), ("M200c", "M200c"), ("R200c_ckpc", "R200c")):
        vals = np.asarray(mordor[col], float)
        out[key] = np.array([vals[row[int(s)]] if int(s) in row else np.nan for s in out["halo_ids"]])

    zhat = out["zhat"]
    for kind in ("ap", "prof"):
        mom = {c: [a[f"{kind}_{c}_{n}"][keep] for n in ("M", "Sx", "Sv", "SL")] for c in ("stars", "gas")}
        mom["gas"] = [he_factor * q for q in mom["gas"]]
        mom["bar"] = [s + g for s, g in zip(mom["stars"], mom["gas"])]
        r0 = v0 = None
        if frame == "baryons":
            with np.errstate(invalid="ignore", divide="ignore"):
                r0, v0 = centre_of_mass(*mom["bar"][:3])
        elif frame != "own":
            raise ValueError(f"frame must be 'own' or 'baryons', not {frame!r}")
        for c, (M, S_x, S_v, S_L) in mom.items():
            with np.errstate(invalid="ignore", divide="ignore"):
                j = angular_momentum(M, S_x, S_v, S_L, r0, v0) / M[..., None]
            out[f"{c}_{kind}_M"] = M
            out[f"{c}_{kind}_j"] = j
            out[f"{c}_{kind}_jz"] = np.einsum("i...k,ik->i...", j, zhat)
            out[f"{c}_{kind}_jabs"] = np.linalg.norm(j, axis=-1)
    return out
