#!/bin/bash
#SBATCH --job-name=lattefp
#SBATCH --output=lattefp.out
#SBATCH --error=lattefp.err
#SBATCH --time=4:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=5
#SBATCH --mem-per-cpu=4G

export SLURM_CPUS_PER_TASK=5
export LATTEFP_SLURM_CPUS_PER_TASK=5
# submitit workers inherit this job's environment; with their own --mem,
# a leftover SLURM_MEM_PER_CPU makes srun abort ("mutually exclusive")
unset SLURM_MEM_PER_CPU

# Load conda (adjust module name to your system)
#module purge
#module load conda          # or: module load miniconda3/..., anaconda3/...

# Initialize conda for bash (required so `conda activate` works)
#eval "$(conda shell.bash hook)"

# Activate your conda environment
#conda activate lattefp-dev  # replace with your env name
# Run your Python script
#PYTHONPATH=/home/gupta872/scr/libefp/lib64 
python lattefp.py cutoff trioxane 8.0
