# LattEFP

LattEFP is a Python workflow for evaluating Effective Fragment Potential (EFP)
crystal lattice energies, preparing SAPT dimer corrections, and optimizing
rigid-fragment crystal structures.

## Requirements

- Python 3.12 (the Conda environment in [`make_conda_env.md`](make_conda_env.md)
  uses this version)
- NumPy, SciPy, `pylibefp`/libefp, `submitit`, and `tqdm`
- Psi4 for SAPT calculations; GAMESS for generating EFP potentials

`pylibefp`/libefp and the molecular input data are external to this repository
and must be installed or prepared separately. The scripts expect crystal data
under a sibling `x23/` directory, for example `../x23/benzene/`.

## Quick start

From the repository directory, prepare a lattice from a CIF file:

```bash
python lattefp.py mklattice /path/to/structure.cif auto 8.0
```

This creates lattice files under `../x23/<structure>/`. To evaluate a system
whose input files and EFP potential are already prepared there:

```bash
python lattefp.py latticefp <system>
```

To prepare a new EFP potential, create the GAMESS input files, run the
generated MAKEFP jobs, then combine their output:

```bash
python lattefp.py makefp /path/to/structure.cif <basis>
python lattefp.py hybrid <system>
```

For rigid-fragment optimization, use either:

```bash
python opt_lattefp.py <system> [config.ini]
python opt_lattefp_sym.py <system> [config.ini]
```

See each script's usage and the example settings in [`config.ini`](config.ini)
for additional options. The `run_*.sh` scripts are examples configured for a
SLURM cluster and may need editing for your environment.
