# -*- coding: utf-8 -*-
"""
Symmetry-constrained (tied-DOF) rigid-fragment optimization of a crystal.

Usage:  python opt_lattefp_sym.py <system> [config.ini] [--out DIR] [--maxiter N]
                                  [--verify] [--cif FILE] [--r-dimer R]

Differences from opt_lattefp.py
  * libefp is run with symmetry = true: every fragment of the (single) .efp is an
    image of ONE symmetry-unique fragment (fragment 0), so the lattice energy costs
    ~O(N) instead of ~O(N^2).
  * The only free variables are the 6 DOFs of the unique fragment
        q = [dx dy dz (Angstrom)  dtheta_x dtheta_y dtheta_z (rad)]
    (per fragment TYPE; translation of the centre of mass and a lab-frame rotation vector about it,
    both relative to the starting structure). All other fragments are regenerated
    from them at every step:
        - the other molecules of the unit cell by the space-group operation that
          maps molecule 0 onto them (found numerically from ini_<system>.xyz),
        - all other cells by lattice translations (same as opt_lattefp.py).
    The crystal therefore keeps its starting space group and its unit-cell periodicity,
    and the box is fixed.
  * libefp's symmetric path has no analytic gradient (no polarization gradient,
    unique-fragment-only forces), so the gradient is a central finite difference of the
    symmetric energy along the tied DOFs (13 energies per gradient).

Reads   x23/<system>/ini_<system>.xyz       unit cell (n_mol rigid molecules)
        x23/<system>/<system>_super.xyz     super lattice (box, replicas)
        x23/<system>/<system>.efp           EFP parameters (ONE unique fragment)
        config.ini                          [settings] libefp options, [optimization]
If the two xyz files are missing they are built from the CIF with
mk_lattice.make_lattice (as `lattefp.py mklattice ... auto r_dimer`).

Limits (checked at start-up, the run stops with an error otherwise)
  * several fragment types are supported (<system>_1.efp, <system>_2.efp, ... as written by
    lattefp; types are found geometrically, numbered by first appearance). Every unit-cell
    molecule must be a proper rigid image (same atom order) of the first molecule of its
    type; each type has its own 6 DOFs. Mirror-image molecules are separate types (own .efp).
    Molecules on special positions with permuted atom order are not handled yet.
  * 'symmetry = true' tells libefp that all fragments are equivalent; it is the
    caller's job to keep them so, which the tied DOFs do.
"""

import os
import sys
import time
import argparse
from pathlib import Path

import numpy as np
import pylibefp
from pylibefp.exceptions import PolNotConverged
from scipy.optimize import minimize

from calc_efp_energy import read_settings
from mk_lattice import perpendicular_widths, cell_vectors, make_lattice
from opt_lattefp import read_xyz, write_xyz, read_opt_settings, b2a, a2b, X23_ROOT

MASS = {"H": 1.008, "C": 12.011, "N": 14.007, "O": 15.999, "F": 18.998,
        "P": 30.974, "S": 32.06, "CL": 35.45, "BR": 79.904}
TIE_TOL = 1e-3          # Angstrom, max rms deviation of an image from the rigid map
H_TRANS = 1.0e-3        # Angstrom, finite-difference step
H_ROT = 2.0e-3          # rad,      finite-difference step


def rodrigues(v):
    """Rotation matrix (acting on column vectors) for rotation vector v (rad)."""
    t = np.linalg.norm(v)
    if t < 1e-15:
        return np.eye(3)
    k = v / t
    K = np.array([[0.0, -k[2], k[1]], [k[2], 0.0, -k[0]], [-k[1], k[0], 0.0]])
    return np.eye(3) * np.cos(t) + np.sin(t) * K + (1.0 - np.cos(t)) * np.outer(k, k)


def fit_rigid(A, B):
    """Best map B_i ~ R A_i + t (same atom order). Returns R, t, rmsd. Tries a proper
    and an improper R and returns the better one."""
    Am, Bm = A.mean(0), B.mean(0)
    U, _, Vt = np.linalg.svd((A - Am).T @ (B - Bm))
    d0 = np.linalg.det(Vt.T @ U.T)
    best = None
    for d in (d0, -d0):
        R = Vt.T @ np.diag([1.0, 1.0, d]) @ U.T
        t = Bm - R @ Am
        rmsd = np.sqrt((((A @ R.T + t) - B) ** 2).sum(1).mean())
        if best is None or rmsd < best[2]:
            best = (R, t, rmsd)
    return best


class SymLattice:
    """Super lattice of rigid fragments driven by the 6 tied DOFs of the unique fragment."""

    def __init__(self, name, config_file, x23_root=X23_ROOT, cif=None, r_dimer=8.0):
        self.name = name
        self.config_file = config_file
        d = Path(x23_root) / name
        self.dir = d
        ini, sup = d / f"ini_{name}.xyz", d / f"{name}_super.xyz"
        if not (ini.is_file() and sup.is_file()):
            cif = Path(cif) if cif else d / f"{name}.cif"
            if not cif.is_file():
                raise FileNotFoundError(f"{ini.name}/{sup.name} missing and no CIF at {cif}")
            print(f"Building cell and super lattice from {cif} (r_dimer {r_dimer} A)")
            make_lattice(str(cif), None, r_dimer, d)
        sym_c, xyz_c, _ = read_xyz(ini)
        sym_s, xyz_s, comment = read_xyz(sup)

        head = comment.split()
        self.dims = [int(v) for v in head[0].split("x")]
        self.box = [float(v) for v in head[2:8]]            # super-cell box (A, deg)
        cell = [self.box[i] / self.dims[i] for i in range(3)] + self.box[3:]
        self.lattice = cell_vectors(*cell)                  # unit-cell vectors (rows, A)
        self.ncells = int(np.prod(self.dims))

        self.settings = read_settings(config_file)

        # fragment types: <name>.efp (one type) or <name>_1.efp, <name>_2.efp, ... as in lattefp
        if (d / f"{name}.efp").is_file():
            self.tnames = [name]
        else:
            self.tnames = []
            while (d / f"{name}_{len(self.tnames) + 1}.efp").is_file():
                self.tnames.append(f"{name}_{len(self.tnames) + 1}")
        if not self.tnames:
            raise FileNotFoundError(f"no {name}.efp or {name}_1.efp in {d}")
        probe = pylibefp.core.efp()
        probe.add_potential(self.tnames, fragpath=str(d))
        probe.add_fragment(self.tnames)
        tsym = [[a["symbol"].upper() for a in probe.get_frag_atoms(t)]
                for t in range(len(self.tnames))]
        tmass = [np.array([a["mass"] for a in probe.get_frag_atoms(t)])
                 for t in range(len(self.tnames))]
        del probe

        def segment(syms, xyz):
            """split the atom list into molecules by element sequence; returns list of slices"""
            out, pos = [], 0
            while pos < len(syms):
                for ts in tsym:
                    if [x.upper() for x in syms[pos:pos + len(ts)]] == ts:
                        out.append(slice(pos, pos + len(ts)))
                        pos += len(ts)
                        break
                else:
                    raise ValueError(f"atoms at index {pos} match no fragment of {self.tnames}")
            return out
        seg_c, seg_s = segment(sym_c, xyz_c), segment(sym_s, xyz_s)
        cell_mols = [xyz_c[sl].copy() for sl in seg_c]
        super_mols = [xyz_s[sl] for sl in seg_s]
        self.nmol, self.nsuper = len(cell_mols), len(super_mols)
        self.sym_c, self.sym_s = sym_c, sym_s
        self.cell_mols0 = cell_mols

        # geometric type of each unit-cell molecule (proper rigid image of the type representative)
        self.rep, self.mol_type, self.ops = [], [], []   # rep: unit-cell index of each type
        for m, mol in enumerate(cell_mols):
            for t, r in enumerate(self.rep):
                if len(cell_mols[r]) != len(mol) or \
                        [x.upper() for x in sym_c[seg_c[r]]] != [x.upper() for x in sym_c[seg_c[m]]]:
                    continue
                R, tr, rmsd = fit_rigid(cell_mols[r], mol)
                if rmsd < TIE_TOL and np.linalg.det(R) > 0:
                    self.mol_type.append(t)
                    self.ops.append((R, tr))
                    break
            else:
                self.rep.append(m)
                self.mol_type.append(len(self.rep) - 1)
                self.ops.append((np.eye(3), np.zeros(3)))
        self.nt = len(self.rep)
        if self.nt != len(self.tnames):
            raise ValueError(f"found {self.nt} geometric fragment types but {len(self.tnames)} "
                             f".efp files ({self.tnames})")
        # types are numbered by first appearance; the efp atom order must equal the xyz order
        for t in range(self.nt):
            if [x.upper() for x in sym_c[seg_c[self.rep[t]]]] != tsym[t]:
                raise ValueError(f"type {self.tnames[t]}: element order differs from its .efp file")
        self.tmass = tmass
        self.c0 = [np.average(cell_mols[self.rep[t]], axis=0, weights=tmass[t])
                   for t in range(self.nt)]            # rotation centres (COM)

        # every super-lattice molecule = unit-cell molecule + lattice translation
        inv = np.linalg.inv(self.lattice)
        self.src = np.zeros(self.nsuper, dtype=int)
        self.shift = np.zeros((self.nsuper, 3))
        for s_ in range(self.nsuper):
            for m in range(self.nmol):
                if len(cell_mols[m]) != len(super_mols[s_]):
                    continue
                delta = super_mols[s_] - cell_mols[m]
                if np.ptp(delta, axis=0).max() > 1e-3:
                    continue
                frac = delta.mean(axis=0) @ inv
                if np.abs(frac - np.round(frac)).max() < 1e-3:
                    self.src[s_], self.shift[s_] = m, delta.mean(axis=0)
                    break
            else:
                raise ValueError(f"super molecule {s_} is not a translated unit-cell molecule")
        self.cell_index = [int(np.where((self.src == m) &
                           (np.abs(self.shift).max(axis=1) < 1e-3))[0][0])
                           for m in range(self.nmol)]
        self.frag_names = [self.tnames[self.mol_type[self.src[s_]]] for s_ in range(self.nsuper)]
        self.nq = 6 * self.nt
        self.efp = self._build_efp(symmetry=True)

    # ------------------------------------------------------------ structure
    def atoms(self, q):
        """List (one per super fragment) of atom coordinates (natm, 3) in Angstrom for the
        tied DOFs q (6 per fragment type)."""
        q = np.asarray(q, float)
        P = []
        for t in range(self.nt):
            qt = q[6 * t:6 * t + 6]
            P.append((self.cell_mols0[self.rep[t]] - self.c0[t]) @ rodrigues(qt[3:]).T
                     + self.c0[t] + qt[:3])
        images = [P[self.mol_type[m]] @ R.T + tr for m, (R, tr) in enumerate(self.ops)]
        return [images[self.src[s]] + self.shift[s] for s in range(self.nsuper)]

    def _set_structure(self, efp, q):
        at = self.atoms(q)
        for s in range(self.nsuper):
            efp.set_frag_coordinates(s, "points", (at[s][:3] * a2b).ravel().tolist())

    def _build_efp(self, symmetry, q=None):
        names = self.frag_names
        efp = pylibefp.core.efp()
        efp.add_potential(self.tnames, fragpath=str(self.dir))
        efp.add_fragment(names)
        self._set_structure(efp, np.zeros(self.nq) if q is None else q)
        efp.prepare()
        opts = dict(self.settings)
        opts["symmetry"] = bool(symmetry)  # set ONCE, before the first compute: libefp builds
        opts["print"] = 0                  # its symmetry classes in set_opts
        if opts["enable_pbc"]:
            swf = float(np.min(perpendicular_widths(*self.box)) / 2)
            xr = min(swf, 10.0)
            opts.update({"swf_cutoff": swf * a2b, "xr_cutoff": xr * a2b})
            efp.set_periodic_box([v * a2b for v in self.box[:3]] + self.box[3:])
        opts.update({"elec": True, "pol": True, "disp": True, "xr": True})
        efp.set_opts(opts)
        return efp

    # ------------------------------------------------------- energy, gradient
    def energy(self, q):
        """Lattice energy per unit cell (Eh)."""
        self._set_structure(self.efp, q)
        self.efp.compute(do_gradient=False)
        return self.efp.get_energy()["total"] / self.ncells

    def energy_grad(self, q):
        """Energy per cell and its gradient w.r.t. q (Eh/A for translations, Eh/rad for
        rotations) from central differences of the symmetric energy."""
        q = np.asarray(q, float)
        e0 = self.energy(q)
        g = np.zeros(self.nq)
        for k in range(self.nq):
            h = H_TRANS if k % 6 < 3 else H_ROT
            dq = np.zeros(self.nq)
            dq[k] = h
            g[k] = (self.energy(q + dq) - self.energy(q - dq)) / (2.0 * h)
        return e0, g

    def verify_symmetry_off(self, q):
        """Energy per cell of the same structure with symmetry OFF (slow; fresh object)."""
        efp = self._build_efp(symmetry=False, q=q)
        efp.compute(do_gradient=False)
        return efp.get_energy()["total"] / self.ncells

    def cell_xyz(self, q):
        at = self.atoms(q)
        return np.concatenate([at[i] for i in self.cell_index])

    def super_xyz(self, q):
        return np.concatenate(self.atoms(q))


# ------------------------------------------------------------- optimizer
def optimize(name, config_file, out_dir=None, maxiter=None, verify=False, cif=None, r_dimer=8.0, ftol=1e-12):
    cfg = read_opt_settings(config_file)
    if maxiter is not None:
        cfg["maxiter"] = maxiter
    cfg["ftol"] = ftol   # scipy: stop when (E_k - E_k+1)/max(|E|,1) <= ftol
    lat = SymLattice(name, config_file, cif=cif, r_dimer=r_dimer)
    out = Path(out_dir) if out_dir else Path(f"symopt_{name}")
    out.mkdir(parents=True, exist_ok=True)
    scale = np.tile([cfg["trans_scale"]] * 3 + [cfg["rot_scale"]] * 3, lat.nt)

    print(f"System {name}: {lat.nmol} molecules/cell x {lat.ncells} cells = {lat.nsuper} "
          f"fragments; {lat.nt} fragment type(s) {lat.tnames}; symmetry ON, {lat.nq} tied variables "
          f"(6 per type)")
    print(f"Box {lat.box}; settings {lat.settings}")
    print(f"Optimizer {cfg['method']}, gtol {cfg['gtol']:.1e}, maxiter {cfg['maxiter']}; "
          f"outputs in {out}\n", flush=True)

    traj = out / f"symopt_{name}.xyz"
    dofs_file = out / f"symopt_{name}_dofs.txt"
    dofs_file.write_text("")
    state = {"n": 0, "t0": time.time()}

    def report(e, g, q):
        state["n"] += 1
        print(f"=== Step {state['n']}  ({time.time() - state['t0']:.1f} s) ===")
        print(f"Energy per unit cell: {e:.12f} Eh")
        print(f"RMS gradient: {np.sqrt(np.mean(g**2)):.3e}   Max gradient: {np.max(np.abs(g)):.3e}")
        print("q  dx[A] dy[A] dz[A]  dth_x dth_y dth_z [rad]: " + " ".join(f"{v:11.6f}" for v in q))
        print("g  " + " ".join(f"{v:11.3e}" for v in g), flush=True)
        write_xyz(traj, lat.sym_c, lat.cell_xyz(q), f"step {state['n']} E = {e:.12f}",
                  "w" if state["n"] == 1 else "a")
        with open(dofs_file, "a") as f:
            f.write(f"step {state['n']} E {e:.12f} " + " ".join(f"{v:.8f}" for v in q) + "\n")

    def objective(xs):
        q = xs * scale
        try:
            e, g = lat.energy_grad(q)
        except PolNotConverged:
            state["n"] += 1
            print(f"=== Step {state['n']}: polarization did not converge; returning penalty "
                  "energy so the line search backs off\n", flush=True)
            return 1.0, np.zeros(lat.nq)
        report(e, g, q)
        return e, g * scale

    xs = np.zeros(lat.nq)
    iters_left = cfg["maxiter"]
    for _ in range(cfg["max_restarts"] + 1):
        half = np.tile([cfg["max_step_trans"]] * 3 + [cfg["max_step_rot"]] * 3, lat.nt) / scale
        result = minimize(objective, xs, method=cfg["method"], jac=True,
                          bounds=list(zip(xs - half, xs + half)),
                          options={"gtol": cfg["gtol"], "ftol": cfg["ftol"],
                                   "maxiter": iters_left, "maxls": 50})
        xs = result.x
        iters_left -= result.nit
        e, g = lat.energy_grad(xs * scale)
        if np.max(np.abs(g)) <= cfg["gtol"] or iters_left <= 0:
            break

    q_opt = xs * scale
    converged = bool(np.max(np.abs(g)) <= cfg["gtol"])
    print(("Optimization converged" if converged else "Warning - gradient tolerance NOT reached")
          + f": max|g| = {np.max(np.abs(g)):.3e} (gtol {cfg['gtol']:.1e}); {result.message}")
    print(f"Final energy per unit cell: {e:.12f} Eh")
    print("Final tied DOFs q:", q_opt)

    write_xyz(out / f"symopt_ini_{name}.xyz", lat.sym_c, lat.cell_xyz(q_opt),
              "Separated into molecules (symmetry-constrained optimized)")
    write_xyz(out / f"symopt_{name}_super.xyz", lat.sym_s, lat.super_xyz(q_opt),
              f"{'x'.join(map(str, lat.dims))} cell, " + " ".join(f"{v:.3f}" for v in lat.box))
    print(f"Wrote symopt_ini_{name}.xyz, symopt_{name}_super.xyz in {out}")
    if verify:
        t = time.time()
        e_off = lat.verify_symmetry_off(q_opt)
        print(f"VERIFY symmetry OFF at final structure: {e_off:.12f}  (symmetry ON {e:.12f}, "
              f"diff {abs(e_off - e):.2e} Eh/cell; {time.time() - t:.0f} s)")
    return {"energy": e, "gradient": g, "q": q_opt, "success": converged, "result": result}


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("system")
    ap.add_argument("config", nargs="?", default=str(Path(__file__).with_name("config.ini")))
    ap.add_argument("--out", default=None, help="output directory (default ./symopt_<system>)")
    ap.add_argument("--maxiter", type=int, default=None)
    ap.add_argument("--verify", action="store_true",
                    help="recompute the final structure with symmetry OFF (slow) and compare")
    ap.add_argument("--cif", default=None, help="CIF to build the cell from if xyz files are missing")
    ap.add_argument("--ftol", type=float, default=1e-12, help="relative energy-change tolerance (Eh)")
    ap.add_argument("--r-dimer", type=float, default=8.0)
    a = ap.parse_args()
    optimize(a.system, a.config, a.out, a.maxiter, a.verify, a.cif, a.r_dimer, a.ftol)
