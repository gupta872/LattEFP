#!/bin/bash
#SBATCH --job-name=lattefp_gcheck
#SBATCH --output=grad_check.%j.out
#SBATCH --error=grad_check.%j.err
#SBATCH --time=1:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem-per-cpu=2G
#SBATCH --partition=cpu
#SBATCH --account=lslipche
#SBATCH --qos=standby
export PYTHONPATH=/home/gupta872/scr/libefp/lib64 OMP_NUM_THREADS=16
cd /home/gupta872/scr/lattefp/timing
/home/gupta872/.conda/envs/lattefp-dev/bin/python grad_check.py 2>&1 | grep -v "POTENTIAL\|EFP fragment\|LIBEFP\|IND DIPOLES"
