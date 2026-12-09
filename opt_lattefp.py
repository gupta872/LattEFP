# -*- coding: utf-8 -*-
"""
Optimize the rigid-fragment DOFs of a crystal unit cell with scipy.optimize.minimize.

Usage:  python opt_lattefp.py <system> [config.ini]      (e.g. benzene)

Reads  x23/<system>/ini_<system>.xyz       unit cell (n_mol rigid molecules)
       x23/<system>/<system>_super.xyz     super lattice (defines box + replicas)
       x23/<system>/<system>.efp           EFP parameters (ONE unique fragment)
       config.ini                          [settings] libefp options, [optimization]

Variables : [x y z a b c] of each unit-cell molecule (xyz in Angstrom, abc in rad).
            The super lattice is rebuilt at every step by translating the
            unit-cell molecules by the lattice vectors; the box is held fixed.
Energy    : libefp energy of the whole super lattice (symmetry = false: every
            fragment pair within the cutoffs), divided by the number of unit
            cells = energy per unit cell (Eh).
Gradient  : analytic libefp gradient on every fragment (force + torque), torques
            converted to dE/d(Euler angle), then summed over the replicas of each
            unit-cell molecule (they share the same DOFs) and divided by the
            number of cells.
Output    : printed (and flushed) at EVERY energy/gradient evaluation.
"""

import sys
import os
import time
import configparser
from pathlib import Path

import numpy as np
import pylibefp
from pylibefp.exceptions import PolNotConverged
from scipy.optimize import minimize

from calc_efp_energy import read_settings
from mk_lattice import perpendicular_widths, cell_vectors

b2a = 0.529177
a2b = 1.0 / b2a
X23_ROOT = Path(__file__).resolve().parent.parent / "x23"


# ----------------------------------------------------------------- input
def read_xyz(path):
    with open(path) as f:
        n = int(f.readline().split()[0])
        comment = f.readline().rstrip("\n")
        sym, xyz = [], []
        for _ in range(n):
            s = f.readline().split()
            sym.append(s[0])
            xyz.append([float(v) for v in s[1:4]])
    return sym, np.array(xyz), comment


def write_xyz(path, sym, xyz, comment, mode="w"):
    with open(path, mode) as f:
        f.write(f"{len(sym)}\n{comment}\n")
        for s, (x, y, z) in zip(sym, xyz):
            f.write(f"{s:<3} {x:14.8f} {y:14.8f} {z:14.8f}\n")


def read_opt_settings(filename):
    c = configparser.ConfigParser()
    c.read(filename)
    o = c["optimization"] if c.has_section("optimization") else {}
    g = lambda k, d, t=str: t(o[k]) if k in o else d
    return {
        "method": g("method", "L-BFGS-B"),
        "gtol": g("gtol", 1e-4, float),
        "maxiter": g("maxiter", 500, int),
        "max_restarts": g("max_restarts", 20, int),
        # largest move of any unit-cell DOF within one L-BFGS call (Angstrom, rad)
        "max_step_trans": g("max_step_trans", 0.5, float),
        "max_step_rot": g("max_step_rot", 0.2, float),
        "trans_scale": g("trans_scale", 10.0, float),
        "rot_scale": g("rot_scale", 1.0, float),
    }


class Lattice:
    """Super lattice of rigid fragments driven by the unit-cell DOFs."""

    def __init__(self, name, config_file):
        self.name = name
        d = X23_ROOT / name
        self.dir = d
        sym_c, xyz_c, _ = read_xyz(d / f"ini_{name}.xyz")
        sym_s, xyz_s, comment = read_xyz(d / f"{name}_super.xyz")

        # box and cell dimensions from the super file header: "5x5x5 cell, a b c al be ga"
        head = comment.split()
        self.dims = [int(v) for v in head[0].split("x")]
        self.box = [float(v) for v in head[2:8]]            # super-cell box (A, deg)
        cell = [self.box[i] / self.dims[i] for i in range(3)] + self.box[3:]
        self.lattice = cell_vectors(*cell)                  # unit-cell vectors (rows, A)
        self.ncells = int(np.prod(self.dims))

        # one fragment = one .efp; molecules in both xyz files are consecutive blocks
        self.settings = read_settings(config_file)
        probe = pylibefp.core.efp()
        probe.add_potential([name], fragpath=str(d))
        probe.add_fragment([name])
        self.natm = len(probe.get_frag_atoms(0))
        del probe
        if len(sym_c) % self.natm or len(sym_s) % self.natm:
            raise ValueError("xyz atom counts are not multiples of the fragment size")
        self.nmol = len(sym_c) // self.natm                 # molecules per unit cell
        self.nsuper = len(sym_s) // self.natm
        self.sym_c, self.sym_s = sym_c, sym_s
        cell_mols = xyz_c.reshape(self.nmol, self.natm, 3)
        super_mols = xyz_s.reshape(self.nsuper, self.natm, 3)

        # map every super-lattice molecule to a unit-cell molecule + lattice translation
        inv = np.linalg.inv(self.lattice)
        self.src = np.zeros(self.nsuper, dtype=int)
        self.shift = np.zeros((self.nsuper, 3))             # Angstrom
        for s in range(self.nsuper):
            for m in range(self.nmol):
                delta = super_mols[s] - cell_mols[m]
                if np.ptp(delta, axis=0).max() > 1e-3:
                    continue
                frac = delta.mean(axis=0) @ inv
                if np.abs(frac - np.round(frac)).max() < 1e-3:
                    self.src[s], self.shift[s] = m, delta.mean(axis=0)
                    break
            else:
                raise ValueError(f"super molecule {s} is not a translated unit-cell molecule")
        self.cell_index = [int(np.where((self.src == m) &
                           (np.abs(self.shift).max(axis=1) < 1e-3))[0][0])
                           for m in range(self.nmol)]

        # starting DOFs of the unit-cell molecules (libefp 'points' -> xyzabc)
        tmp = pylibefp.core.efp()
        tmp.add_potential([name] * self.nmol, fragpath=str(d))
        tmp.add_fragment([name] * self.nmol)
        for m in range(self.nmol):
            tmp.set_frag_coordinates(m, "points", (cell_mols[m, :3] * a2b).ravel().tolist())
        tmp.prepare()
        x0 = np.array(tmp.get_coordinates(), float).reshape(-1, 6)
        x0[:, :3] *= b2a
        self.x0 = x0.flatten()
        del tmp

        self._build_efp(d)

    def _build_efp(self, d):
        names = [self.name] * self.nsuper
        efp = pylibefp.core.efp()
        efp.add_potential(names, fragpath=str(d))
        efp.add_fragment(names)
        self.efp = efp
        self.set_dofs(self.x0)
        efp.prepare()

        opts = dict(self.settings)
        opts["symmetry"] = False          # full lattice -> analytic gradients
        opts["print"] = 0                 # silence libefp (per-iteration dipole/energy dumps)
        if opts["enable_pbc"]:
            swf = float(np.min(perpendicular_widths(*self.box)) / 2)
            xr = min(swf, 10.0)
            opts.update({"swf_cutoff": swf * a2b, "xr_cutoff": xr * a2b})
            efp.set_periodic_box([v * a2b for v in self.box[:3]] + self.box[3:])
        opts.update({"elec": True, "pol": True, "disp": True, "xr": True})
        efp.set_opts(opts)

    def set_dofs(self, x):
        d = np.asarray(x, float).reshape(self.nmol, 6)
        for s in range(self.nsuper):
            c = d[self.src[s]].copy()
            c[:3] = (c[:3] + self.shift[s]) * a2b
            self.efp.set_frag_coordinates(s, "xyzabc", c.tolist())

    def energy_grad(self, x):
        """Energy per unit cell (Eh) and its gradient w.r.t. the unit-cell DOFs
        (Eh/Angstrom for xyz, Eh/rad for abc)."""
        self.set_dofs(x)
        self.efp.compute(do_gradient=True)
        energy = self.efp.get_energy()["total"] / self.ncells
        gr = np.array(self.efp.get_gradient(), float).reshape(-1, 6)
        euler = np.asarray(x, float).reshape(self.nmol, 6)[:, 3:]
        g = np.zeros((self.nmol, 6))
        for s in range(self.nsuper):
            m = self.src[s]
            tx, ty, tz = gr[s, 3:]
            sa, ca = np.sin(euler[m, 0]), np.cos(euler[m, 0])
            sb, cb = np.sin(euler[m, 1]), np.cos(euler[m, 1])
            g[m, :3] += gr[s, :3] / b2a
            # libefp torque -> dE/d(a,b,c), as efp_torque_to_derivative()
            g[m, 3:] += [tz, ca * tx + sa * ty, sb * sa * tx - sb * ca * ty + cb * tz]
        return energy, g.flatten() / self.ncells

    def cell_atoms(self):
        out = []
        for s in self.cell_index:
            out += [(a["x"] * b2a, a["y"] * b2a, a["z"] * b2a)
                    for a in self.efp.get_frag_atoms(s)]
        return np.array(out)

    def super_atoms(self):
        out = []
        for s in range(self.nsuper):
            out += [(a["x"] * b2a, a["y"] * b2a, a["z"] * b2a)
                    for a in self.efp.get_frag_atoms(s)]
        return np.array(out)


# ------------------------------------------------------------- optimizer
def optimize(name, config_file):
    cfg = read_opt_settings(config_file)
    lat = Lattice(name, config_file)
    x0 = lat.x0
    nvar = len(x0)
    scale = np.tile([cfg["trans_scale"]] * 3 + [cfg["rot_scale"]] * 3, lat.nmol)

    print(f"System {name}: {lat.nmol} molecules/cell x {lat.ncells} cells "
          f"= {lat.nsuper} fragments, {nvar} variables")
    print(f"Box {lat.box}; settings {lat.settings}")
    print(f"Optimizer {cfg['method']}, gtol {cfg['gtol']:.1e}, maxiter {cfg['maxiter']}\n",
          flush=True)

    traj = lat.dir / f"opt_{name}.xyz"
    state = {"n": 0, "t0": time.time()}

    energy_grad = lat.energy_grad

    def report(e, g, x):
        state["n"] += 1
        print(f"=== Step {state['n']}  ({time.time() - state['t0']:.1f} s) ===")
        print(f"Energy per unit cell: {e:.12f} Eh")
        print(f"RMS gradient: {np.sqrt(np.mean(g**2)):.3e}   "
              f"Max gradient: {np.max(np.abs(g)):.3e}")
        print("Unit-cell DOFs   x[A] y[A] z[A]   a[rad] b[rad] c[rad]   |  gradient")
        for m, (row, grow) in enumerate(zip(x.reshape(-1, 6), g.reshape(-1, 6))):
            print(f" frag {m}: " + " ".join(f"{v:11.6f}" for v in row)
                  + "  | " + " ".join(f"{v:10.2e}" for v in grow))
        write_xyz(traj, lat.sym_c, lat.cell_atoms(), f"step {state['n']} E = {e:.12f}",
                  "w" if state["n"] == 1 else "a")
        print(flush=True)

    dofs_file = lat.dir / f"opt_{name}_dofs.txt"
    dofs_file.write_text("")                 # fresh file for this run

    def objective(xs):
        x = xs * scale
        try:
            e, g = energy_grad(x)
        except PolNotConverged:
            # overlapping molecules: tell the line search this point is very bad
            state["n"] += 1
            print(f"=== Step {state['n']}  ({time.time() - state['t0']:.1f} s) ===")
            print("WARNING: polarization did not converge at this trial point; "
                  "returning penalty energy 1.0 Eh so the line search backs off\n", flush=True)
            return 1.0, np.zeros(nvar)
        report(e, g, x)
        with open(dofs_file, "a") as f:
            f.write(f"step {state['n']} E {e:.12f} " + " ".join(f"{v:.8f}" for v in x) + "\n")
        return e, g * scale

    xs = x0 / scale
    iters_left = cfg["maxiter"]
    for _ in range(cfg["max_restarts"] + 1):
        # box around the current point: no single call can move a DOF further than
        # max_step_*, which keeps the first line-search step away from overlapping molecules
        half = np.tile([cfg["max_step_trans"]] * 3 + [cfg["max_step_rot"]] * 3, lat.nmol) / scale
        result = minimize(objective, xs, method=cfg["method"], jac=True,
                          bounds=list(zip(xs - half, xs + half)),
                          options={"gtol": cfg["gtol"], "ftol": 0.0,
                                   "maxiter": iters_left, "maxls": 50})
        xs = result.x
        iters_left -= result.nit
        e, g = energy_grad(xs * scale)       # verify on the unscaled gradient
        if np.max(np.abs(g)) <= cfg["gtol"] or iters_left <= 0:
            break

    x_opt = xs * scale
    converged = bool(np.max(np.abs(g)) <= cfg["gtol"])
    lat.set_dofs(x_opt)
    print(("Optimization converged" if converged else "Warning - gradient tolerance NOT reached")
          + f": max|g| = {np.max(np.abs(g)):.3e} (gtol {cfg['gtol']:.1e}); {result.message}")
    print(f"Final energy per unit cell: {e:.12f} Eh")
    print("Final unit-cell DOFs:\n", x_opt.reshape(-1, 6))

    write_xyz(lat.dir / f"opt_ini_{name}.xyz", lat.sym_c, lat.cell_atoms(),
              "Separated into molecules (optimized)")
    write_xyz(lat.dir / f"opt_{name}_super.xyz", lat.sym_s, lat.super_atoms(),
              f"{'x'.join(map(str, lat.dims))} cell, " + " ".join(f"{v:.3f}" for v in lat.box))
    print(f"Wrote opt_ini_{name}.xyz, opt_{name}_super.xyz in {lat.dir}")
    return {"energy": e, "gradient": g, "dofs": x_opt.reshape(-1, 6),
            "success": converged, "result": result}


if __name__ == "__main__":
    system = sys.argv[1]
    cfg_file = sys.argv[2] if len(sys.argv) > 2 else Path(__file__).with_name("config.ini")
    optimize(system, cfg_file)
