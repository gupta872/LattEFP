# -*- coding: utf-8 -*-
"""
Created on Mon May 18 10:54:42 2026

@author: SG
"""

"""
Assumes that the unit cell geometry and the super lattice xyz are present
in the current directory, passes the system details to pylibefp and calculates
total EFP energy of the system
"""
import sys
import csv
import numpy as np
import os
import pickle
import shutil
import subprocess
import time
import util
from pathlib import Path
import submitit
from tqdm.auto import tqdm
from mk_lattice import make_lattice as mk, get_molecules 
from makefp_inp import makefp_inp
from scipy.spatial.transform import Rotation as R
from calc_efp_energy import calc_efp_energy
from calc_sapt_energy import sapt_energy

b2a = 0.529177
a2b = 1.0 / b2a

STATE_FILE = Path("mol_info.pkl")
SUPER_FILE = Path("super_info.pkl")
PAIRWISE_FILE = Path("efp_out.pkl")
SCRATCH_ROOT = Path(os.getenv("LATTEFP_SAPT_DIR", "/scratch/negishi/gupta872/sapt"))
SAPT_SCRATCH_ROOT = SCRATCH_ROOT.parent / "sapt_scratch"
EFP_ROOT = SCRATCH_ROOT.parent / "efp"
PROJECT_DIR = Path(__file__).resolve().parent
X23_ROOT = PROJECT_DIR.parent / "x23"

SLURM_TIMEOUT_MIN = int(os.getenv("LATTEFP_SLURM_TIMEOUT_MIN", "240"))
SLURM_CPUS_PER_TASK = int(
    os.getenv("LATTEFP_SLURM_CPUS_PER_TASK", os.getenv("SLURM_CPUS_PER_TASK", "5"))
)
SLURM_MEM_GB = int(os.getenv("LATTEFP_SLURM_MEM_GB", "8"))
SLURM_ARRAY_PARALLELISM = os.getenv("LATTEFP_SLURM_ARRAY_PARALLELISM")
SLURM_MAX_ARRAY_SIZE = int(os.getenv("LATTEFP_SLURM_MAX_ARRAY_SIZE", "1000"))
SLURM_PARTITION = "cpu"
SLURM_ACCOUNT = "lslipche"
SLURM_QOS = "standby"

def system_dir(name):
    return X23_ROOT / name

def state_file(name):
    return system_dir(name) / STATE_FILE

def super_file(name):
    return system_dir(name) / SUPER_FILE

def super_xyz_file(name):
    return system_dir(name) / f"{name}_super.xyz"

def read_box(name):
    with super_xyz_file(name).open("r", encoding="utf-8") as fxyz:
        fxyz.readline()
        return [float(value) for value in fxyz.readline().split()[2:]]

def save_state(mols, FILE, name):
    # tag the state with its system so a later command cannot pick up another system's molecules
    FILE.parent.mkdir(parents=True, exist_ok=True)
    with FILE.open("wb") as f:
        pickle.dump({"system": name, "data": mols}, f)

def load_state(FILE, name):
    if not FILE.exists():
        raise FileNotFoundError(
            f"No lattice state for {name} at {FILE}. Run "
            f"`python lattefp.py mklattice path/to/{name}.cif ...` first."
        )
    with FILE.open("rb") as f:
        state = pickle.load(f)
    system = state.get("system") if isinstance(state, dict) else None
    if system != name:
        owner = system if system else "an unknown system (old untagged format)"
        raise ValueError(
            f"{FILE} belongs to {owner}, not {name}. "
            f"Rerun `python lattefp.py mklattice path/to/{name}.cif ...`."
        )
    return state["data"]

def system_scratch_dir(name):
    return SCRATCH_ROOT / name

def system_sapt_scratch_dir(name):
    return SAPT_SCRATCH_ROOT / name

def system_efp_dir(name):
    return EFP_ROOT / name

def system_gamess_dir(name):
    return system_dir(name) / "gamess_makefp"

def transfer_system_files(name, cif_file=None, require_cif=True, efp_files=None):
    # geometry files are written straight into the system directory; only
    # inputs living elsewhere (the CIF, GAMESS outputs) are copied in here
    system_dir = X23_ROOT / name
    system_dir.mkdir(parents=True, exist_ok=True)
    for geometry_file in (f"ini_{name}.xyz", f"{name}_super.xyz"):
        if not (system_dir / geometry_file).is_file():
            raise FileNotFoundError(
                f"Expected system file was not found in {system_dir}: {geometry_file}"
            )
    cif_source = Path(cif_file) if cif_file else Path(f"{name}.cif")
    if require_cif or cif_source.is_file():
        destination = system_dir / cif_source.name
        source = cif_source if cif_source.is_file() else destination
        if not source.is_file():
            raise FileNotFoundError(
                f"Expected CIF file was not found: {cif_source}"
            )
        if source.resolve() != destination.resolve():
            shutil.copy2(source, destination)

    if efp_files is None:
        efp_files = [Path(f"{name}.efp")] if Path(f"{name}.efp").is_file() else []
    for source in efp_files:
        if not source.is_file():
            raise FileNotFoundError(f"Expected GAMESS EFP output was not found: {source}")
        destination = system_dir / source.name
        if source.resolve() != destination.resolve():
            shutil.copy2(source, destination)
    print(f"Copied system files to {system_dir}")

def build_param_file(name, system_dir, basis_pairs):
    system_dir = Path(system_dir)
    combiner = Path(__file__).resolve().with_name("create_hybrid_basis_mod.py")
    if not combiner.is_file():
        raise FileNotFoundError(f"Hybrid basis combiner script not found: {combiner}")

    if not basis_pairs:
        raise FileNotFoundError(f"No GAMESS MAKEFP basis-file pairs were generated for {name}.")

    output_files = []
    for small_basis, large_basis in basis_pairs:
        if not small_basis.is_file():
            raise FileNotFoundError(f"Could not find {small_basis.name} in {system_dir}.")
        if not large_basis.is_file():
            raise FileNotFoundError(f"Could not find {large_basis.name} in {system_dir}.")
        subprocess.run(
            [sys.executable, str(combiner), str(small_basis), str(large_basis)],
            check=True,
            cwd=str(system_dir),
        )
        output_file = system_dir / f"{small_basis.name.removesuffix('_smbasis.efp')}.efp"
        # GAMESS names the fragment group $FRAGNAME; libefp looks it up by the file's name
        lines = output_file.read_text().splitlines(keepends=True)
        lines = [
            f" ${output_file.stem}\n" if line.strip() == "$FRAGNAME" else line
            for line in lines
        ]
        output_file.write_text("".join(lines))
        output_files.append(output_file)

    return output_files[0]


def get_atom_info(self):
    
    return [self.name, self.x, self.y, self.z]

def check_rmsd(mol1, mol2, weights=None, allow_reflection=False):

    """RMSD of mol1 (mobile) onto mol2 (reference), fixed atom order."""
    w = np.ones(len(mol1)) if weights is None else np.asarray(weights, float)
    Pc = mol1 - np.average(mol1, axis=0, weights=w)
    Qc = mol2 - np.average(mol2, axis=0, weights=w)
    _, rssd = R.align_vectors(Qc, Pc, weights=w)
    best = rssd / np.sqrt(w.sum())
    if allow_reflection:
        _, rssd_m = R.align_vectors(Qc, Pc * [-1, 1, 1], weights=w)
        best = min(best, rssd_m / np.sqrt(w.sum()))
    return best

RMSD_TOLERANCE = 0.001  # Angstrom

def fragment_rows(fragment):
    """[element, x, y, z] rows for a fragment of Atom objects or rows."""
    return [
        get_atom_info(atom) if hasattr(atom, "name") else list(atom)
        for atom in fragment
    ]

def same_fragment(frag1, frag2):
    # same element sequence and superimposable by a proper rotation
    # (no reflection: a mirror image needs its own EFP parameters)
    rows1, rows2 = fragment_rows(frag1), fragment_rows(frag2)
    if [row[0] for row in rows1] != [row[0] for row in rows2]:
        return False
    coords1 = np.array([row[1:] for row in rows1], dtype=float)
    coords2 = np.array([row[1:] for row in rows2], dtype=float)
    return check_rmsd(coords1, coords2) < RMSD_TOLERANCE

def find_unique_fragments(mols):
    unique = []
    for i, mol in enumerate(mols):
        frag = fragment_rows(mol)
        if not any(same_fragment(frag, u) for u in unique):
            unique.append(frag)
            print(f"Fragment {i} is unique (type {len(unique) - 1})")
    print(f"Unique fragments: {len(unique)} of {len(mols)}")

    return unique

def make_gamess_inp(path_to_cif, basis, mols, output_directory):
    name = Path(path_to_cif).stem
    cell_files = [f'ini_{name}.xyz', f'{name}_super.xyz']
    structure_directory = system_dir(name)
    missing_files = [
        file for file in cell_files if not (structure_directory / file).is_file()
    ]
    if missing_files:
        raise FileNotFoundError(
            f"Structure files not found in {structure_directory}: "
            f"{', '.join(missing_files)}"
        )
    if not mols:
        raise ValueError("No molecule state is available. Run mklattice before makefp.")

    print("Structure files found!")
    print("Number of molecules:", len(mols))
    unique = find_unique_fragments(mols)
    print("Number of unique fragments:", len(unique))

    basis_pairs = []
    # fragment types are numbered from 1, as in assign_frag_type; a single type keeps the bare name
    for frag_index, umol in enumerate(unique, start=1):
        if len(unique) == 1:
            frag_index = None
        makefp_inp(name, umol, frag_index, basis, output_directory=output_directory)
        fragment_name = name if frag_index is None else f"{name}_{frag_index}"
        basis_pairs.append((
            Path(output_directory) / f"{fragment_name}_smbasis.efp",
            Path(output_directory) / f"{fragment_name}_lgbasis.efp",
        ))
    return basis_pairs

def assign_frag_type(uniq, frags):
    frag_type =[]
    for i in range(len(frags)):
        for j in range(len(uniq)):
            if same_fragment(frags[i], uniq[j]):
                frag_type.append(j+1)
                break
        else:
            raise ValueError(f"Fragment {i} matches none of the unique fragments")
                
    return frag_type
 
def efp_energy(name, uniq, super_mols, outfile):
    input_path = Path(name)
    name = input_path.stem
    fragment_path = system_dir(name)
    print("No of unique frags:", len(uniq))
    print("Lattice fragments:", len(super_mols))
    frag_type = assign_frag_type(uniq, super_mols)
    box = read_box(name)
    
    energy = calc_efp_energy(
        name, uniq, super_mols, frag_type, box, outfile, fragment_path=fragment_path
    )
    
    return energy

def parse_sapt_outputs(directory):
    total_energy = 0.0
    for output_file in Path(directory).glob("0_*.log"):
        if not output_file.is_file():
            continue
        with output_file.open("r", encoding="utf-8") as fsapt:
            for line in fsapt:
                if "Total SAPT0" in line:
                    total_energy += float(line.split()[2]) * 1e-3
    return total_energy

def parse_sapt_wall_time(directory):
    total_wall_time = 0.0
    for output_file in Path(directory).glob("0_*.log"):
        if not output_file.is_file():
            continue
        with output_file.open("r", encoding="utf-8") as fsapt:
            for line in fsapt:
                if line.strip().startswith("Total time:"):
                    fsapt.readline()  # skip the next line
                    fsapt.readline()  # skip the next line
                    tot_time_line = fsapt.readline()
                    total_wall_time += float(tot_time_line.split()[6])
                    break
    return total_wall_time

def parse_efp_outputs(directory):
    total_energy = 0.0
    for output_file in Path(directory).rglob("*.out"):
        if not output_file.is_file():
            continue
        with output_file.open("r", encoding="utf-8") as fefp:
            for line in fefp:
                if "TOTAL" in line and "PAIRWISE" not in line:
                    total_energy += float(line.split()[1])
                    break
    return total_energy

def parse_efp_dimer_outputs(directory):
    total_energy = 0.0
    for output_file in Path(directory).glob("*.out"):
        if not output_file.is_file() or not output_file.stem.isdigit():
            continue
        with output_file.open("r", encoding="utf-8") as fefp:
            for line in fefp:
                if "TOTAL" in line and "PAIRWISE" not in line:
                    total_energy += float(line.split()[1])
                    break
    return total_energy

def print_saptcorr_pairs(name):
    super_mols = load_state(super_file(name), name)
    box = read_box(name)

    ligand_coords = np.array([
        get_atom_info(atom)[1:] for atom in super_mols[0]
    ])
    sapt_dir = system_scratch_dir(name)
    efp_dir = system_efp_dir(name)

    pair_energies = []
    for sapt_file in sorted(sapt_dir.glob("0_*.log")):
        fragment_index = int(sapt_file.stem.split("_")[1])
        fragment_coords = np.array([
            get_atom_info(atom)[1:] for atom in super_mols[fragment_index]
        ])
        minimum_distance = minimum_fragment_distance(
            fragment_coords, ligand_coords, np.array(box)
        )

        sapt_energy = None
        with sapt_file.open("r", encoding="utf-8") as fsapt:
            for line in fsapt:
                if "Total SAPT0" in line:
                    sapt_energy = float(line.split()[2]) * 1e-3
                    break

        efp_energy = None
        efp_file = efp_dir / f"{fragment_index}.out"
        with efp_file.open("r", encoding="utf-8") as fefp:
            for line in fefp:
                if "TOTAL" in line and "PAIRWISE" not in line:
                    efp_energy = float(line.split()[1])
                    break

        pair_energies.append(
            (
                minimum_distance,
                fragment_index,
                sapt_energy,
                efp_energy,
                sapt_energy - efp_energy,
            )
        )

    header = [
        "Pair",
        "Frag no.",
        "Minimum distance (A)",
        "SAPT energy (Eh)",
        "EFP energy (Eh)",
        "SAPT-EFP (Eh)",
    ]
    rows = []
    print(
        "Pair  Frag no.  Minimum distance (A)  SAPT energy (Eh)"
        "  EFP energy (Eh)  SAPT-EFP (Eh)"
    )
    for (
        minimum_distance,
        fragment_index,
        sapt_energy,
        efp_energy,
        correction,
    ) in sorted(
        pair_energies, key=lambda pair: pair[0]
    ):
        row = [
            f"0-{fragment_index}",
            fragment_index,
            f"{minimum_distance:.6f}",
            f"{sapt_energy:.12f}",
            f"{efp_energy:.12f}",
            f"{correction:.12f}",
        ]
        rows.append(row)
        print(
            f"0-{fragment_index:<4} {fragment_index:>8} {minimum_distance:>20.6f}"
            f" {sapt_energy:>16.12f} {efp_energy:>15.12f}"
            f" {correction:>15.12f}"
        )

    output_dir = system_dir(name)
    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = output_dir / "sapt_corr_pairs.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as fcsv:
        writer = csv.writer(fcsv)
        writer.writerow(header)
        writer.writerows(rows)
    print(f"Saved SAPT pair CSV to {csv_path}")

def parse_efp_total(output_file):
    total_energy = None
    with Path(output_file).open("r", encoding="utf-8") as fefp:
        for line in fefp:
            fields = line.split()
            if fields and fields[0] == "TOTAL" and len(fields) >= 2:
                total_energy = float(fields[-1])
    if total_energy is None:
        raise ValueError(f"No final EFP total found in {output_file}")
    return total_energy
"""
def rot_matrix_from_points(p1, p2, p3):
    r12 = p2 - p1
    r13 = p3 - p1

    r12 = r12 / np.linalg.norm(r12)
    r13 = r13 / np.linalg.norm(r13)

    dot = np.dot(r12, r13)
    r13 = r13 - dot * r12

    cross = np.cross(r12, r13)

    r13 = r13 / np.linalg.norm(r13)
    cross = cross / np.linalg.norm(cross)

    return np.column_stack([r12, r13, cross])
"""
"""def calc_center_of_mass(name, fragment, frag_flag):
    frag_pts = np.array([[atom.x, atom.y, atom.z] for atom in fragment[:3]])

    if frag_flag == 0:
        ref_pts = parse_reference_geometries(f"../x23/{name}/{name}.efp")
    else:
        ref_pts = REFERENCE_GEOMETRIES

    p1, p2, p3 = frag_pts[0], frag_pts[1], frag_pts[2]

    R1 = rot_matrix_from_points(p1, p2, p3)
    R2 = rot_matrix_from_points(ref_pts[0], ref_pts[1], ref_pts[2])

    R = R1 @ R2.T
    p1_rotated = R @ ref_pts[0]
    com = p1 - p1_rotated

    return com
"""
def calc_center_of_mass(fragment):
    total_mass = 0.0
    com = np.zeros(3)

    for atom in fragment:
        mass = util.get_mass(atom.name)
        com += mass * np.array([atom.x, atom.y, atom.z])
        total_mass += mass

    return com / total_mass

def lattice_matrix(box):
    a, b, c = box[:3]
    alpha, beta, gamma = np.deg2rad(box[3:6]) if len(box) >= 6 else (np.pi / 2,) * 3
    cell = np.array([
        [a, 0.0, 0.0],
        [b * np.cos(gamma), b * np.sin(gamma), 0.0],
        [
            c * np.cos(beta),
            c * (np.cos(alpha) - np.cos(beta) * np.cos(gamma)) / np.sin(gamma),
            0.0,
        ],
    ])
    cell[2, 2] = np.sqrt(c**2 - cell[2, 0]**2 - cell[2, 1]**2)
    return cell

def check_pbc(name, fragment, ligand, box):
    ligand_com = calc_center_of_mass(ligand)
    fragment_com = calc_center_of_mass(fragment)

    diff = fragment_com - ligand_com
    cell = lattice_matrix(box)
    inverse_cell = np.linalg.inv(cell)
    fractional_diff = diff @ inverse_cell
    initial_shift = np.round(fractional_diff).astype(int)
    initial_translation = initial_shift @ cell
    best_translation = initial_translation
    best_distance = np.linalg.norm(diff - initial_translation)

    # Search all lattice translations that could improve the initial rounded image.
    bounds = best_distance * np.linalg.norm(inverse_cell, axis=0)
    ranges = [
        range(
            int(np.ceil(fractional_diff[i] - bounds[i] - 1e-10)),
            int(np.floor(fractional_diff[i] + bounds[i] + 1e-10)) + 1,
        )
        for i in range(3)
    ]
    for i in ranges[0]:
        for j in ranges[1]:
            for k in ranges[2]:
                translation = np.array([i, j, k]) @ cell
                distance = np.linalg.norm(diff - translation)
                if distance < best_distance:
                    best_translation = translation
                    best_distance = distance

    coords = np.array([[atom.x, atom.y, atom.z] for atom in fragment])
    wrapped_coords = coords - best_translation

    return wrapped_coords

def minimum_fragment_distance(fragment, ligand, box):
    cell = lattice_matrix(box)

    displacement = fragment[:, None, :] - ligand[None, :, :]
    fractional = displacement @ np.linalg.inv(cell)
    fractional -= np.round(fractional)
    minimum_image = fractional @ cell
    return np.linalg.norm(minimum_image, axis=2).min()

def run_process_dimer(args):
    return process_dimers(*args)

def process_dimers(subdirs, system, cutoff, ifrag, mols):
    print(f"[worker] starting fragment {ifrag}", flush=True)
    osapt = subdirs["sapt"]
    oefp = subdirs["efp"]
    box = system["box"]
    name = system["name"]
    mol0_coords = system["ligand_coordinates"]
    uniq = system["unique"]
    mol0 = system["mol0"]

    if ifrag == 0:
        return None  # ligand itself, nothing to compute

    coords = []
    for i in range(len(mols)):
        coords.append(get_atom_info(mols[i])[1:])
    coords = np.array(coords)
    min_dist = minimum_fragment_distance(coords, mol0_coords, np.array(box))
    print("Fragment no and minimum monomer separation:", ifrag, min_dist)

    if min_dist > cutoff:
        return None

    print(f"Calculating SAPT and EFP interaction energies for fragment {ifrag} and ligand")
    efp = efp_energy(name, uniq, np.array([mol0, mols]), os.path.join(oefp, f'{ifrag}.out'))

    # calculating PBC geometry for SAPT calculation
    pbc_coords = check_pbc(name, mols, mol0, np.array(box))
    for i in range(len(mols)):
        
        mols[i].x, mols[i].y, mols[i].z = pbc_coords[i][0], pbc_coords[i][1], pbc_coords[i][2]

    print(f"Fragment {ifrag} coordinates after PBC wrapping:\n{mols}")

    job = (
        f"dimer_0_{ifrag}",
        np.array([mol0, mols]),
        os.path.join(subdirs["sapt"], f"0_{ifrag}.log"),
        subdirs["sapt_scratch"],
    )
    sapt_result = sapt_energy(job)

    if sapt_result["status"] != "OK":
        raise RuntimeError(sapt_result["status"])

    correction = sapt_result["energy_hartree"] - efp["total"]
    return ifrag, correction

def check_cutoff(name, super_mols, uniq, cutoff):
    
    box = read_box(name)

    mol0 = super_mols[0]
    mol0_coords = []
    system_dir = system_scratch_dir(name)
    osapt = system_dir
    oefp = system_efp_dir(name)
    os.makedirs(osapt, exist_ok=True)
    os.makedirs(oefp, exist_ok=True)
    os.makedirs(EFP_ROOT, exist_ok=True)
    os.makedirs(system_sapt_scratch_dir(name), exist_ok=True)

    for i in range(len(mol0)):
        mol0_coords.append(get_atom_info(mol0[i])[1:])
    mol0_coords = np.array(mol0_coords)
    
    frag_index = []
    sapt_corr = 0.0

    subdirs = {
        "sapt": osapt,
        "efp": oefp,
        "sapt_scratch": system_sapt_scratch_dir(name),
    }

    system = {
        "box": box,
        "name": name,
        "ligand_coordinates": mol0_coords,
        "unique": uniq,
        "mol0": mol0,
    }

    # filter by cutoff before submitting so only dimers within range become Slurm tasks
    jobs = []
    for ifrag, fragment in enumerate(super_mols):
        if ifrag == 0:
            continue
        coords = np.array([get_atom_info(atom)[1:] for atom in fragment])
        if minimum_fragment_distance(coords, mol0_coords, np.array(box)) <= float(cutoff):
            jobs.append((subdirs, system, float(cutoff), ifrag, fragment))
    total_fragments = len(jobs)
    print(
        f"Total fragment candidates: {total_fragments} within {cutoff} A "
        f"(of {len(super_mols) - 1} fragments)",
        flush=True,
    )

    executor = submitit.AutoExecutor(folder=system_dir / ".submitit")
    slurm_parameters = {
        "timeout_min": SLURM_TIMEOUT_MIN,
        "cpus_per_task": SLURM_CPUS_PER_TASK,
        "mem_gb": SLURM_MEM_GB,
        "slurm_account": SLURM_ACCOUNT,
    }
    if SLURM_PARTITION:
        slurm_parameters["slurm_partition"] = SLURM_PARTITION
    if SLURM_ARRAY_PARALLELISM:
        slurm_parameters["slurm_array_parallelism"] = int(SLURM_ARRAY_PARALLELISM)
    if SLURM_QOS:
        slurm_parameters["slurm_qos"] = SLURM_QOS
    executor.update_parameters(**slurm_parameters)

    # Slurm rejects arrays larger than MaxArraySize, so submit in chunks
    submitted_jobs = []
    for start in range(0, total_fragments, SLURM_MAX_ARRAY_SIZE):
        submitted_jobs.extend(
            executor.map_array(
                run_process_dimer, jobs[start:start + SLURM_MAX_ARRAY_SIZE]
            )
        )
    print(
        f"Submitted {total_fragments} fragment jobs to Slurm; "
        f"polling for completion...",
        flush=True,
    )

    results = []
    completed = 0
    skipped = 0
    pending = set(range(total_fragments))

    while pending:
        for job_index in tuple(pending):
            job = submitted_jobs[job_index]
            if not job.done():
                continue

            result = job.result()
            pending.remove(job_index)
            completed += 1
            if result is None:
                skipped += 1
            else:
                results.append(result)

            ifrag = jobs[job_index][3]
            remaining = total_fragments - completed
            print(
                f"Progress: {completed}/{total_fragments} completed, "
                f"{remaining} remaining, {len(results)} SAPT dimers, "
                f"{skipped} skipped by cutoff (fragment {ifrag})",
                flush=True,
            )

        if pending:
            time.sleep(10)

    return results
           
def main():
    
    command = sys.argv[1]
    args = sys.argv[2:]
    mols = []
    #cutoff = sys.argv[2]
    
    # RUN AS python lattefp.py mklattice path/to/cif_file dim_xXdim_yXdim_z
    # or      python lattefp.py mklattice path/to/cif_file auto dimer_cutoff (recommended)
    if command == 'mklattice' and len(args) in (2, 3):
        name = Path(args[0]).stem
        if args[1].lower() == 'auto':
            r_dimer = float(args[2]) if len(args) == 3 else 8.0
            print(args[0], f"auto super-cell for dimer cutoff {r_dimer} A")
            mols, super_mols = mk(args[0], None, r_dimer, system_dir(name))
        else:
            dim = args[1].split('X')
            box_size = [int(x) for x in dim]
            print(args[0], box_size)
            mols, super_mols = mk(args[0], box_size, output_directory=system_dir(name))
        transfer_system_files(name, args[0])
        save_state(mols, state_file(name), name)
        save_state(super_mols, super_file(name), name)
        print(f"Saved lattice state to {state_file(name).parent}")
    #basis = sys.argv[2]
    # calls cell_magic code to build the unit cell and super lattice xyz
    
    if command == 'makefp' and len(args) == 2: #Run as python lattefp.py makefp path/to/cif_file basis_name
        basis = args[1]
        name = Path(args[0]).stem
        mols = load_state(state_file(name), name)
        job_dir = system_gamess_dir(name)
        basis_pairs = make_gamess_inp(args[0], basis, mols, job_dir)
        print(f"GAMESS input files are in {job_dir.resolve()}")
        for pair in basis_pairs:
            for output in pair:
                print(f"  {output.with_suffix('.inp').name}")
        print("Run the GAMESS MAKEFP jobs from that directory, then run "
              f"`python lattefp.py hybrid {name}`.")

    if command == 'hybrid' and len(args) == 1: #Run as python lattefp.py hybrid name_of_system
        # collects the GAMESS MAKEFP outputs and combines each pair into one .efp
        name = Path(args[0]).stem
        job_dir = system_gamess_dir(name)
        target_dir = system_dir(name)
        gamess_pairs = []
        small_files = sorted(job_dir.glob(f"{name}_[0-9]*_smbasis.efp"))
        if (job_dir / f"{name}_smbasis.efp").is_file():
            small_files.insert(0, job_dir / f"{name}_smbasis.efp")
        for small in small_files:
            large = small.with_name(small.name.replace("_smbasis.efp", "_lgbasis.efp"))
            if not large.is_file():
                raise FileNotFoundError(f"Missing GAMESS EFP output: {large}")
            print(f"Found EFP basis pair: {small.name}, {large.name}")
            gamess_pairs.append((small, large))
        if not gamess_pairs:
            raise FileNotFoundError(
                f"No GAMESS EFP outputs ({name}[_<type>]_smbasis.efp) found in {job_dir}. "
                f"Run the MAKEFP jobs there first."
            )
        transfer_system_files(
            name,
            require_cif=False,
            efp_files=[output for pair in gamess_pairs for output in pair],
        )
        system_basis_pairs = [
            (target_dir / small.name, target_dir / large.name)
            for small, large in gamess_pairs
        ]
        final_efp = build_param_file(name, target_dir, system_basis_pairs)
        print(f"Created final EFP file: {final_efp}")

    # calculates EFP energy of the crystal lattice using PyLibEFP
    if command == 'latticefp' and len(args) == 1: #Run as python lattefp.py latticefp name_of_system
        name = Path(args[0]).stem
        mols = load_state(state_file(name), name)
        uniq = find_unique_fragments(mols)
        super_mols = load_state(super_file(name), name)
        out_file = system_efp_dir(name) / "super.out"
        out_file.parent.mkdir(parents=True, exist_ok=True)
        efp_energy(name, uniq, super_mols, out_file)
        total_energy = parse_efp_total(out_file)
        print(f"EFP total energy: {total_energy:.12f}")
        
    if command == 'cutoff' and len(args) == 2: # Run as python lattefp.py cutoff name_of_system cutoff_value
        print("Making EFP and SAPT directories for individual dimer calculations")
        name = Path(args[0]).stem
        mols = load_state(state_file(name), name)
        uniq = find_unique_fragments(mols)
        super_mols = load_state(super_file(name), name)
        corr = check_cutoff(name, super_mols, uniq, args[1])
        print(corr)
        
    if command == 'saptcorr' and len(args) == 1: # Run as python lattefp.py saptcorr name_of_system
        name = Path(args[0]).stem
        print_saptcorr_pairs(name)
        sapt_correction = (
            parse_sapt_outputs(system_scratch_dir(name))
            - parse_efp_dimer_outputs(system_efp_dir(name))
        )
        print(f"SAPT dimer correction: {sapt_correction:.12f}")

    if command == 'cle' and len(args) == 1: # Run as python lattefp.py cle name_of_system
        name = Path(args[0]).stem
        sapt_system_dir = system_scratch_dir(name)
        efp_system_dir = system_efp_dir(name)
        sapt_correction = (
            parse_sapt_outputs(sapt_system_dir)
            - parse_efp_dimer_outputs(efp_system_dir)
        )
        sapt_wall_time = parse_sapt_wall_time(sapt_system_dir)
        many_body_efp_energy = parse_efp_total(efp_system_dir / "super.out")
        corrected_energy = sapt_correction + many_body_efp_energy
        print(f"SAPT dimer correction: {sapt_correction:.12f}")
        print(f"Many-body EFP energy: {many_body_efp_energy:.12f}")
        print(f"Corrected lattice energy: {corrected_energy:.12f}")
        print(f"Total SAPT wall time: {sapt_wall_time:.2f} mins")
                
if __name__ == "__main__":
    main()
    
    