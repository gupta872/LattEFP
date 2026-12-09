#!/bin/bash
#SBATCH --job-name=cmp_full
#SBATCH --output=compare_full.%j.out
#SBATCH --time=0:20:00
#SBATCH --cpus-per-task=16
#SBATCH --mem-per-cpu=2G
#SBATCH --partition=cpu
#SBATCH --account=lslipche
#SBATCH --qos=standby
export PYTHONPATH=/home/gupta872/scr/libefp/lib64 OMP_NUM_THREADS=16
cd /home/gupta872/scr/lattefp/timing
/home/gupta872/.conda/envs/lattefp-dev/bin/python -u compare_modes.py full 2>&1 | grep -aE "^MODE|^COMP|Error|Trace"
