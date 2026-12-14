# LattEFP

LattEFP is a Python workflow for evaluating Effective Fragment Potential (EFP)
crystal lattice energies, preparing SAPT dimer corrections, and optimizing
rigid-fragment crystal structures.

## Requirements

- Python 3.12 (the Conda environment in [`make_conda_env.md`](make_conda_env.md)
  uses this version)
- NumPy, SciPy, `submitit`, and `tqdm`
- PyLibEFP/libefp and Psi4, which must be installed separately (Psi4 is used
  for SAPT calculations)
- GAMESS for generating EFP potentials

The molecular input data are also external to this repository. The scripts
expect crystal data under a sibling `x23/` directory, for example
`../x23/benzene/`.

## Workflow

From the repository directory, prepare a lattice from a CIF file:

```bash
python lattefp.py mklattice /path/to/structure.cif auto 8.0
```

In `auto` mode, the last argument is the dimer cutoff in angstroms. A dimer
qualifies when the closest distance between any atom in one molecule and any
atom in the other is at or below this value. LattEFP chooses a supercell large
enough to include those dimers without damping them at the EFP switching
cutoff. If omitted, the cutoff defaults to `8.0` angstroms. You can instead
provide explicit replication dimensions, such as `2X2X2`, in place of `auto`.

This creates lattice files under `../x23/<structure>/`. To generate a new EFP
potential, create the GAMESS input files, run the generated MAKEFP jobs, then
combine their output:

```bash
python lattefp.py makefp /path/to/structure.cif <basis>
python lattefp.py hybrid <system>
```

Optimize the rigid-fragment geometry before the energy-prediction step:

```bash
python opt_lattefp.py <system> [config.ini]
# Or use the symmetry-constrained optimizer:
python opt_lattefp_sym.py <system> [config.ini]
```

The optimizer reports the final EFP energy and writes optimized XYZ files.
For a separate lattice energy evaluation, run:

```bash
python lattefp.py latticefp <system>
```

`latticefp` evaluates the system state saved during lattice preparation. The
optimization scripts write separate optimized XYZ files and do not update that
saved state, so update the geometry/state used by `latticefp` if you want to
evaluate the optimized structure.

See each script's usage and the example settings in [`config.ini`](config.ini)
for additional options. The `run_*.sh` scripts are examples configured for a
SLURM cluster and may need editing for your environment.
