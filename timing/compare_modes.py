# Energy components per unit cell at the starting geometry: symmetry on vs off.
import sys, time
sys.path.insert(0, '/home/gupta872/scr/lattefp')
import numpy as np
from opt_lattefp import Lattice

mode = sys.argv[1]                       # "sym" or "full"
L = Lattice('benzene', '/home/gupta872/scr/lattefp/config.ini')
if mode == "sym":
    # same settings as lattefp.py latticefp: symmetry on; rebuild with that option
    L.settings["symmetry"] = True
    import opt_lattefp, pylibefp
    # _build_efp forces symmetry off for the optimizer, so patch the option set afterwards
    orig = pylibefp.core.efp.set_opts
    def set_opts(self, o, *a, **k):
        o = dict(o); o["symmetry"] = True; return orig(self, o, *a, **k)
    pylibefp.core.efp.set_opts = set_opts
    L._build_efp(L.dir)
t = time.time()
L.set_dofs(L.x0); L.efp.compute(do_gradient=False)
e = L.efp.get_energy()
print("MODE", mode, "time", round(time.time() - t, 1))
for k, v in e.items():
    print(f"COMP {mode} {k:28s} {v:16.10f} total  {v / L.ncells:16.10f} per cell")
