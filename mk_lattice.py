# -*- coding: utf-8 -*-
"""
Created on Wed Jun  3 20:29:01 2026
@author: SG

Create and save xyz coordinates of super-cells
"""

import util
import numpy as np
from pathlib import Path

MOLECULAR_BOND_CUTOFF = 1.7

def col(headers, key):
        """Return the column index of the first header containing key."""
        for n, h in enumerate(headers):
            if key in h:
                return n
        return None

def get_element(sline, headers, idx_symbol, idx_label):
    """Return element symbol from type_symbol column or by stripping digits from label."""
    if idx_symbol is not None:
        return sline[idx_symbol]
    label = sline[idx_label]
    return ''.join(c for c in label if c.isalpha())

def get_molecules(system_final, a, b, c, alpha, beta, gamma):
    
    mols = util.find_molecules(
        system_final, a, b, c, alpha, beta, gamma, MOLECULAR_BOND_CUTOFF
    )
    #print('Molecules:', mols)
    
    return mols

def cell_vectors(a, b, c, alpha=90.0, beta=90.0, gamma=90.0):
    """Lattice vectors as rows, in the same convention as util.frac_to_cart."""
    alpha, beta, gamma = np.deg2rad([alpha, beta, gamma])
    beta_term = (np.cos(alpha) - np.cos(beta) * np.cos(gamma)) / np.sin(gamma)
    gamma_term = np.sqrt(np.sin(beta)**2 - beta_term**2)
    return np.array([
        [a, 0.0, 0.0],
        [b * np.cos(gamma), b * np.sin(gamma), 0.0],
        [c * np.cos(beta), c * beta_term, c * gamma_term],
    ])

def perpendicular_widths(a, b, c, alpha=90.0, beta=90.0, gamma=90.0):
    """Distance between opposite faces of the cell along a, b and c.
    libefp allows a switching cutoff of at most half the smallest of these."""
    va, vb, vc = cell_vectors(a, b, c, alpha, beta, gamma)
    volume = abs(np.dot(va, np.cross(vb, vc)))
    return np.array([
        volume / np.linalg.norm(np.cross(vb, vc)),
        volume / np.linalg.norm(np.cross(vc, va)),
        volume / np.linalg.norm(np.cross(va, vb)),
    ])

def _points_frame(p):
    e1 = p[1] - p[0]
    e1 /= np.linalg.norm(e1)
    e2 = (p[2] - p[0]) - np.dot(p[2] - p[0], e1) * e1
    e2 /= np.linalg.norm(e2)
    return np.column_stack([e1, e2, np.cross(e1, e2)])

def libefp_centre(coords, ref_coords):
    """Fragment centre as libefp sees it for 'points' input (first three atoms).

    libefp's centre is the origin of the .efp coordinate frame, carried along
    with the fragment, not the centre of mass. ref_coords is the geometry the
    .efp was generated from, in the .efp frame (Angstrom).
    """
    rot = _points_frame(coords[:3]) @ _points_frame(ref_coords[:3]).T
    return coords[0] - rot @ ref_coords[0]

def choose_supercell(mols, a, b, c, alpha, beta, gamma, r_dimer,
                     ref_coords=None, swf_onset=0.8):
    """Smallest supercell whose switching cutoff (half the smallest box width)
    covers every dimer with a closest-atom distance <= r_dimer, without the
    switching function damping any of them (it starts at swf_onset * cutoff).

    Returns ([na, nb, nc], swf_cutoff, max_centre_distance, n_dimers).
    """
    lattice = cell_vectors(a, b, c, alpha, beta, gamma)
    widths = perpendicular_widths(a, b, c, alpha, beta, gamma)
    coords = [np.array([[atom.x, atom.y, atom.z] for atom in mol]) for mol in mols]
    if ref_coords is None:
        ref_coords = coords[0]  # MAKEFP is run on the first unit-cell molecule

    extent = max(np.ptp(mol, axis=0).max() for mol in coords)
    reach = np.ceil((r_dimer + 2 * extent) / widths).astype(int) + 1
    shifts = np.array([
        [i, j, k]
        for i in range(-reach[0], reach[0] + 1)
        for j in range(-reach[1], reach[1] + 1)
        for k in range(-reach[2], reach[2] + 1)
    ]) @ lattice

    max_centre = 0.0
    n_dimers = 0
    for ligand_index, ligand in enumerate(coords):
        ligand_centre = libefp_centre(ligand, ref_coords)
        for partner_index, partner in enumerate(coords):
            images = partner[None, :, :] + shifts[:, None, :]
            separation = np.linalg.norm(
                images[:, :, None, :] - ligand[None, None, :, :], axis=3
            ).min(axis=(1, 2))
            within = separation <= r_dimer
            if partner_index == ligand_index:
                within &= separation > 1e-6  # the ligand itself
            for image in images[within]:
                centre_distance = np.linalg.norm(
                    libefp_centre(image, ref_coords) - ligand_centre
                )
                max_centre = max(max_centre, centre_distance)
            if ligand_index == 0:
                n_dimers += int(within.sum())

    swf_cutoff = max_centre / swf_onset
    dims = np.ceil(2 * swf_cutoff / widths).astype(int)
    return dims.tolist(), swf_cutoff, max_centre, n_dimers

def make_lattice(cif_name: str, dim: list, r_dimer=None, output_directory=".") -> None:
    """
    Read a .cif file, use symmetry info to create a unit cell,
    and write super-cell XYZ coordinates.

    Args:
        cif_name: Path to the input .cif file.
        dim:      [dima, dimb, dimc] super-cell replication factors, or None
                  to choose them from r_dimer with choose_supercell.
        r_dimer:  Dimer cutoff (Angstrom) used when dim is None.
        output_directory: Directory the XYZ files are written to.
    """
    name = Path(cif_name).stem
    output_directory = Path(output_directory)
    output_directory.mkdir(parents=True, exist_ok=True)

    init_atoms = []
    symm_array = []
    nsymm      = 0
    a = b = c  = 1.0
    alpha = beta = gamma = 90.0

    with open(cif_name, 'r') as cif:
        lines = cif.readlines()

    i = 0
    while i < len(lines):
        line = lines[i]

        if ('# END' in line) or ('1 ChemSpider 274' in line):
            break

        # --- symmetry operations ---
        if '_symmetry_equiv_pos_as_xyz' in line:
            i += 1
            while i < len(lines):
                line = lines[i]
                sline = line.split()
                if not sline or line.startswith('_') or 'loop_' in line:
                    break
                if len(sline) >= 2:
                    elements = sline[1].replace("'", "").split(',')
                    if len(elements) == 3:
                        symm_array.append([e.strip() for e in elements])
                        nsymm += 1
                i += 1
            continue
        print(symm_array)
        # --- unit cell dimensions ---
        if '_cell_length_a'    in line: a     = float(line.split()[1].split('(')[0])
        if '_cell_length_b'    in line: b     = float(line.split()[1].split('(')[0])
        if '_cell_length_c'    in line: c     = float(line.split()[1].split('(')[0])
        if '_cell_angle_alpha' in line: alpha = float(line.split()[1].split('(')[0])
        if '_cell_angle_beta'  in line: beta  = float(line.split()[1].split('(')[0])
        if '_cell_angle_gamma' in line: gamma = float(line.split()[1].split('(')[0])

        # --- fractional atomic coordinates ---
        # read column headers dynamically so any CIF column ordering is handled
        if  line.startswith('_atom_site_label'):
            headers = []
            while i < len(lines):
                line = lines[i]
                print(line)
                if line.strip().startswith('_'):
                    headers.append(line.strip())
                    i += 1
                else:
                    break

            idx_symbol = col(headers, '_atom_site_type_symbol')
            idx_label  = col(headers, '_atom_site_label')
            idx_x      = col(headers, '_atom_site_fract_x')
            idx_y      = col(headers, '_atom_site_fract_y')
            idx_z      = col(headers, '_atom_site_fract_z')
            print(idx_symbol, idx_label, idx_x, idx_y, idx_z)
            max_idx = max(x for x in [idx_x, idx_y, idx_z] if x is not None)

            while i < len(lines):
                line = lines[i]
                sline = line.split()
                if not sline or line.startswith('_') or 'loop_' in line or '#' in line:
                    break
                if len(sline) > max_idx:
                    nam = get_element(sline, headers, idx_symbol, idx_label)
                    x   = float(sline[idx_x].split('(')[0])
                    y   = float(sline[idx_y].split('(')[0])
                    z   = float(sline[idx_z].split('(')[0])
                    init_atoms.append(util.Atom(nam, x, y, z))
                i += 1
            continue

        i += 1

    print("We read this:")
    print(f"  a={a}  b={b}  c={c}")
    print(f"  alpha={alpha}  beta={beta}  gamma={gamma}")
    print(f"  {nsymm} symmetry operation(s) found")
    print(f"  {len(init_atoms)} asymmetric unit atom(s) found")

    util.print_atoms(init_atoms, "Initial Atoms", output_directory / "xxx.xyz")

    # Apply symmetry operations to generate the full unit cell
    all_atoms = []
    for symm in symm_array:
        all_atoms += util.apply_symmetry(init_atoms, symm)

    util.print_atoms(all_atoms, "All atoms", output_directory / "xxxx.xyz")

    # Reconnect molecules across PBC, then convert to Cartesian
    frac_atoms = util.apply_pbc2(
        all_atoms, a, b, c, alpha, beta, gamma, MOLECULAR_BOND_CUTOFF, 0
    )
    system_final = []
    util.frac_to_cart(frac_atoms, system_final, a, b, c, alpha, beta, gamma)

    file_xyz = output_directory / f"ini_{name}.xyz"
    util.print_atoms(system_final, "Separated into molecules", file_xyz)

    # Find molecules and build super-cell
    #mols = util.find_molecules(system_final, a, b, c, alpha, beta, gamma)  # noqa: F841
    mols = get_molecules(system_final, a, b, c, alpha, beta, gamma)

    if dim is None:
        dim, swf_cutoff, max_centre, n_dimers = choose_supercell(
            mols, a, b, c, alpha, beta, gamma, r_dimer
        )
        print(f"Dimers within {r_dimer} A of molecule 0: {n_dimers}")
        print(f"Largest libefp centre separation among them: {max_centre:.3f} A")
        print(f"Required switching cutoff: {swf_cutoff:.3f} A")
        print(f"Chosen super-cell: {dim[0]}x{dim[1]}x{dim[2]}")
    dima, dimb, dimc = dim
    frag_atoms = len(mols[0])
    print("No of atoms in a fragment:", frag_atoms)

    file = output_directory / f"{name}_super.xyz"
    print(file)
    super_list = []
    util.super_cell(system_final, super_list, dima, dimb, dimc, a, b, c, alpha, beta, gamma)
    util.print_atoms(
        super_list,
        f"{dima}x{dimb}x{dimc} cell, {a*dima:.3f} {b*dimb:.3f} {c*dimc:.3f} "
        f"{alpha} {beta} {gamma}",
        file
    )
    nfrags = int(len(super_list)/frag_atoms)
    print("No of fragments in the super lattice:", nfrags)
    super_mols = np.array(super_list).reshape(nfrags,frag_atoms)
    return mols, super_mols.tolist()

#if __name__ == "__main__":
#    make_lattice("your_molecule.cif", [2, 2, 2])