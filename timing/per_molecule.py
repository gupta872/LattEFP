# Interaction energy of each unit-cell molecule with all others (ligand = m), full lattice, symmetry off.
import sys
sys.path.insert(0, '/home/gupta872/scr/lattefp')
import numpy as np
from opt_lattefp import Lattice
L = Lattice('benzene', '/home/gupta872/scr/lattefp/config.ini')
keys = ["electrostatic", "polarization", "dispersion", "exchange_repulsion", "total"]
# ligand 0 already computed (previous job 46200233): sum over all fragments of pairwise[...] = 2 x the 'sum/2' printed there
res = {0: {'electrostatic': -0.00980767*2, 'polarization': -0.00110787*2, 'dispersion': -0.02695370*2, 'exchange_repulsion': 0.01950906*2, 'total': -0.01836018*2}}
for m in range(1, L.nmol):
    L.settings["ligand"] = L.cell_index[m]
    L._build_efp(L.dir)
    L.set_dofs(L.x0); L.efp.compute(do_gradient=False)
    pw = L.efp.get_pairwise_energy()
    res[m] = {k: sum(p[k] for p in pw) for k in keys}
    print(f"PW ligand {m} done", flush=True)
for k in keys:
    v = [res[m][k] for m in range(L.nmol)]
    print(f"PW {k:20s} " + " ".join(f"{x:13.8f}" for x in v) + f"  mean {np.mean(v):13.8f}  (x{L.nmol}/2 = {np.mean(v)*L.nmol/2:.8f} per cell)")
print("PW reference full-lattice per cell: elec -0.0393707697 pol -0.0044036938 disp -0.1080303025 xr 0.0788626774 total -0.0729420887")
print("PW reference sym-mode per cell:     elec -0.0392306818 pol -0.0044377456 disp -0.1078148021 xr 0.0780362233 total -0.0734470063")
