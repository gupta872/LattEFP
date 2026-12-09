#!/bin/bash
#SBATCH --job-name=lattefp_time
#SBATCH --output=time_eval.%j.out
#SBATCH --error=time_eval.%j.err
#SBATCH --time=1:30:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem-per-cpu=2G
#SBATCH --partition=cpu
#SBATCH --account=lslipche
#SBATCH --qos=standby

PY=/home/gupta872/.conda/envs/lattefp-dev/bin/python
export PYTHONPATH=/home/gupta872/scr/libefp/lib64
cd /home/gupta872/scr/lattefp/timing
echo "node: $(hostname)  cpus: $SLURM_CPUS_PER_TASK"

# the two runs go one after the other so they cannot disturb each other
for n in 16 1; do
  echo "=== OMP_NUM_THREADS=$n ==="
  # time -v gives the CPU-vs-wall picture; timeout caps the slow serial run
  OMP_NUM_THREADS=$n timeout 50m /usr/bin/time -v $PY time_eval.py benzene 2>&1 \
    | grep -E "setup|RESULT|Elapsed|Percent of CPU|Maximum resident|Error|Trace"
done
