#!/bin/bash
#SBATCH --job-name=opt_lattefp
#SBATCH --output=opt_lattefp.%j.out
#SBATCH --error=opt_lattefp.%j.err
#SBATCH --time=3:30:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem-per-cpu=2G
#SBATCH --partition=cpu
#SBATCH --account=lslipche
#SBATCH --qos=standby

# Unit-cell optimization: full-lattice (symmetry off) energy + analytic gradient.
# Usage: sbatch run_opt_lattefp.sh [system]     (default: benzene)
SYSTEM=${1:-benzene}
export PYTHONPATH=/home/gupta872/scr/libefp/lib64
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
cd /home/gupta872/scr/lattefp
echo "node: $(hostname)  threads: $OMP_NUM_THREADS  system: $SYSTEM"
# -u: unbuffered, so every step shows up in the .out file as it happens
/home/gupta872/.conda/envs/lattefp-dev/bin/python -u opt_lattefp.py $SYSTEM config.ini
