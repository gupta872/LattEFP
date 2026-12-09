# Compare the analytic (folded) gradient with central finite differences of the same
# full-lattice energy, for a subset of the unit-cell DOFs.
import sys, time
sys.path.insert(0, '/home/gupta872/scr/lattefp')
import numpy as np
from opt_lattefp import Lattice
L = Lattice('benzene', '/home/gupta872/scr/lattefp/config.ini')
x = L.x0.copy()
t = time.time(); e, g = L.energy_grad(x)
print("analytic gradient evaluated in", round(time.time() - t, 1), "s; E/cell", e, flush=True)
h = 1e-3
worst = 0.0
print(f"{'dof':>4} {'analytic':>14} {'finite-diff':>14} {'abs diff':>10}", flush=True)
for i in (0, 2, 3, 5, 7, 10, 11, 22):          # xyz and abc of molecules 0, 1, 3
    xp, xm = x.copy(), x.copy()
    xp[i] += h; xm[i] -= h
    fd = (L.energy_grad(xp)[0] - L.energy_grad(xm)[0]) / (2 * h)
    worst = max(worst, abs(fd - g[i]))
    print(f"{i:4d} {g[i]:14.6e} {fd:14.6e} {abs(fd - g[i]):10.2e}", flush=True)
print("RESULT worst abs diff", f"{worst:.3e}", "(max |analytic| %.3e)" % np.abs(g).max())
