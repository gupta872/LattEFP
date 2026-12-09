import os

#NWORKERS = 8          # Concurrent SAPT calculations
NTHREADS = 4          # Psi4 threads per calculation
MEMORY_PER_JOB = "2 GB"

def add_geometry(text, fragment):
    
    for i in range(len(fragment)):
        
        text += f"{fragment[i].name}\t{fragment[i].x}\t{fragment[i].y}\t{fragment[i].z}\n"
        
    return text

def sapt_energy(job):
    
    label, geometry, ofile, scratch_dir = job
    import psi4
    from pathlib import Path

    scratch = Path(scratch_dir) / label
    scratch.mkdir(parents=True, exist_ok=True)

    try:
        psi4.core.clean()
        psi4.core.clean_options()

        psi4.set_num_threads(NTHREADS)
        psi4.set_memory(MEMORY_PER_JOB)
        # Psi4's per-process I/O manager.
        iom = psi4.core.IOManager.shared_object()
        iom.set_default_path(str(scratch) + "/")
        psi4.set_options({
        "e_convergence": 10,
        "d_convergence": 10,
        "scf_type" : "df",
        "mp2_type" : "df",
        "cc_type": "df",
        "freeze_core" : True})
    
        text = "\n0 1\n"
        text = add_geometry(text, geometry[0])
        text += "--\n"
        text += "0 1\n"
        text = add_geometry(text, geometry[1])
        print(text)
        dimer = psi4.geometry(text)
        psi4.set_output_file(ofile)
        energy = psi4.energy("SAPT0/aug-cc-pvdz", molecule=dimer)

    except Exception as exc:
        return {
            "label": label,
            "energy_hartree": None,
            "status": f"FAILED: {exc}",
        }

    finally:
        # Clear Psi4's internal state before this worker accepts another job.
        try:
            psi4.core.clean()
        except Exception:
            pass
    
    return {
            "label": label,
            "energy_hartree": float(energy),
            "status": "OK",
        }
