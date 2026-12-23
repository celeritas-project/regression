#!/bin/bash
# Run the regression suite (CPU + GPU) for an installed Celeritas on ONE GPU of an ExCL node.
# Submit with submit-excl.sh (sets -c/-w/--gres/-o); direct use:
#   sbatch -p nvidia -w milan0 --gres=gpu:1 -c 32 run-milan0.sbatch [problem-filter ...]   (via submit-excl.sh)
# Env: INSTALL=<install prefix as seen on the node> (default $INSTALL_ROOT/celeritas-release-orange-cuda-v0.7.1-celer-event)
#      INSTALL_ROOT, RUN_ROOT = node-side mounts of /work/install and /work/run.
#SBATCH -J a100-regression-celer
#SBATCH --gres=gpu:1
#SBATCH -t 04:00:00
#SBATCH -o regression-%x-%j.log
set -e
ME=$(id -un)
INSTALL_ROOT=${INSTALL_ROOT:-/home/$ME/claude/install}
RUN_ROOT=${RUN_ROOT:-/home/$ME/claude/run}
# TAG selects the version: install celeritas-release-orange-cuda-$TAG-celer-event, results in results/milan0-$TAG
TAG=${TAG:-v0.7.1}
[ "$TAG" = v0.7.1 ] || export RESULTS_TAG=$TAG
export CELER_INSTALL=${INSTALL:-$INSTALL_ROOT/celeritas-release-orange-cuda-$TAG-celer-event}
. "$RUN_ROOT/regression/celer-cuda-env.sh"   # celer-cuda view (Geant4 11.3), not dunesw

echo "Running on $(hostname) at $(date -Is), job $SLURM_JOB_ID, $SLURM_CPUS_ON_NODE CPUs"
echo "Install: $CELER_INSTALL ($("$CELER_INSTALL/bin/celer-sim" --version 2>&1 | head -1))"
nvidia-smi -L

# GPU occupancy check: report any other process using the GPU(s) before timing anything
echo "--- nvidia-smi pmon (other GPU users) ---"
nvidia-smi pmon -c 1 || true
for pid in $(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null); do
  ps auvww -p "$pid" || true
done
echo "-----------------------------------------"

cd "$RUN_ROOT/regression"
python3 run-problems.py milan0 "$@"
echo "Completed at $(date -Is)"
