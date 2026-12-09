# -*- coding: utf-8 -*-
"""
Created on Wed Sep 18 00:48:27 2024
@author: lab admin
"""

import numpy as np
from pathlib import Path

ATOMIC_NUMBERS = {
    'C': '6.0',
    'H': '1.0',
    'O': '8.0',
    'N': '7.0'
}

CONTROL_TEMPLATE = """\
 $contrl units=angs local=boys runtyp=makefp coord=unique icut=11 $end
 $system timlim=99999 mwords=200 $end
 $scf dirscf=.t. soscf=.f. diis=.t. CONV=1.0d-06 $end
 $DAMP IFTTYP(1)=3,2 IFTFIX(1)=1,1 thrsh=500.0 $end"""

LARGE_BASIS_BLOCK = """\
! Large Basis for polarization, dispersion and exchange repulsion
! EFP parameters for polarization, exchange repulsion and dispersion
 $basis gbasis=n311 ngauss=6 npfunc=2 ndfunc=3 nffunc=1
      diffs=.t. diffsp=.t. $end
 $makefp screen=.f. chtr=.f. disp7=.f. disp8=.f. $end
"""

FRAG_HEADER = """
 $DATA
 fragment
C1
"""

BASIS_ACCD    = " $basis gbasis=accD $end\n"
BASIS_DEFAULT = """\
 $basis gbasis=n31 ngauss=6 npfunc=0 ndfunc=1 nffunc=0
      diffs=.f. diffsp=.f. $end
"""
MAKEFP_SMALL  = " $makefp pol=.f. disp=.f. exrep=.f. chtr=.f. disp7=.f. $end\n"


def write_atom_lines(file_handle, mol):
    """Write atom coordinate lines to a file handle."""
    for atom in mol:
        element = atom[0]
        coords  = atom[1], atom[2], atom[3]
        file_handle.write(
            f"{element}\t{ATOMIC_NUMBERS[element]}\t{coords[0]}\t{coords[1]}\t{coords[2]}\n"
        )


def makefp_inp(
    name: str,
    mol: list,
    frag_index,
    basis: str,
    output_directory: str = ".",
) -> None:
    """
    Generate GAMESS EFP MAKEFP input files.

        Writes two fragment-specific input files:
            - {name}[_{frag_index}]_smbasis.inp : small accD basis for electrostatics
            - {name}[_{frag_index}]_lgbasis.inp : large basis for polarization, dispersion, exchange repulsion

    Args:
        name:  Base name used for output file names.
        mol:   List of [element, x, y, z] rows describing the fragment geometry.
        frag_index: Fragment type, numbered from 1 (matches assign_frag_type),
                    or None when the system has a single fragment type.
        basis: Basis set selector. The supported small basis is 'accD'.
    """
    mol = np.array(mol)
    if basis == 'accD':
        
        small_basis = BASIS_ACCD
    elif basis == 'default':
        small_basis = BASIS_DEFAULT
    else:
        raise ValueError(f"Unsupported basis set: {basis}. Supported values are 'accD' and 'default'., will be extended to support more basis sets in the future.")

    fragment_name = name if frag_index is None else f"{name}_{frag_index}"
    print(f"Generating EFP MAKEFP input files for fragment '{fragment_name}' with basis '{basis}'...")
    small_path = f"{fragment_name}_smbasis.inp"
    large_path = f"{fragment_name}_lgbasis.inp"

    output_directory = Path(output_directory)
    output_directory.mkdir(parents=True, exist_ok=True)
    with (output_directory / small_path).open('w') as fs, \
         (output_directory / large_path).open('w') as fl:
        # --- shared control block ---
        fs.write(CONTROL_TEMPLATE + "\n")
        fl.write(CONTROL_TEMPLATE + "\n")

        # --- basis / makefp directives (differ per file) ---
        fs.write(small_basis)
        fs.write(MAKEFP_SMALL)

        fl.write(LARGE_BASIS_BLOCK)

        # --- geometry block ---
        fs.write(FRAG_HEADER)
        fl.write(FRAG_HEADER)

        write_atom_lines(fs, mol)
        write_atom_lines(fl, mol)

        fs.write(" $END\n")
        fl.write(" $END\n")
    