#!/bin/bash
#SBATCH --job-name=lattefp_2step
#SBATCH --output=two_step.%j.out
#SBATCH --error=two_step.%j.err
#SBATCH --time=1:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem-per-cpu=2G
#SBATCH --partition=cpu
#SBATCH --account=lslipche
#SBATCH --qos=standby
export PYTHONPATH=/home/gupta872/scr/libefp/lib64 OMP_NUM_THREADS=16
cd /home/gupta872/scr/lattefp
/home/gupta872/.conda/envs/lattefp-dev/bin/python opt_lattefp.py benzene timing/cfg_two_step.ini 2>&1 | grep -v "POTENTIAL\|EFP fragment\|LIBEFP\|IND DIPOLES"
