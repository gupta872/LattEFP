

### make sure torch_switch = OFF, in setup.sh #########################

conda create -n lattefp-dev python=3.12 -y

conda activate lattefp-dev

conda install -c conda-forge cmake ninja pybind11 pytest blas-devel numpy c-compiler cxx-compiler fortran-compiler qcelemental psi4 submitit -y

conda env config vars set PYTHONPATH="/home/gupta872/scr/libefp/lib64:$PYTHONPATH"
#conda install -c conda-forge psi4
