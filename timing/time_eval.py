# Times one full-lattice (symmetry off) energy+gradient evaluation of the unit-cell DOFs.
import sys, time, os
sys.path.insert(0, '/home/gupta872/scr/lattefp')
from opt_lattefp import Lattice
t = time.time()
L = Lattice(sys.argv[1], '/home/gupta872/scr/lattefp/config.ini')
print("setup s", round(time.time() - t, 1), "OMP_NUM_THREADS", os.environ.get("OMP_NUM_THREADS"), flush=True)
t = time.time()
e, g = L.energy_grad(L.x0)
print("RESULT time", round(time.time() - t, 1), "E/cell", e, "max|g|", abs(g).max(), flush=True)
