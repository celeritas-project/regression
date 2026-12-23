# Environment for the "celer-cuda" spack view (Geant4 11.3, CUDA 12.9, no dunesw).
# Source (don't execute). Used for building and running the regression suite.
export SPACK_ENV=/auto/projects/celeritas/spack/var/spack/environments/celer-cuda
export SPACK_ENV_VIEW=/auto/projects/celeritas/view/cuda
export CUDA_HOME=$SPACK_ENV_VIEW
export CMAKE_PREFIX_PATH=$SPACK_ENV_VIEW
export PATH=$SPACK_ENV_VIEW/bin:$PATH
export LD_LIBRARY_PATH=$SPACK_ENV_VIEW/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
# Geant4 data directories (G4LEDATA, ...)
eval "$(geant4-config --datasets | awk '{print "export " $2 "=" $3}')"
