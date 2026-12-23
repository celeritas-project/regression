#!/bin/bash
# Submit the regression suite to an ExCL GPU node (default milan0 / A100) from the container.
# Usage: submit-excl.sh [problem-filter ...]      e.g. submit-excl.sh testem15
# Env: NODE (milan0), PARTITION (nvidia; never milan-long: it is preempted by nvidia jobs), TIME (04:00:00, the nvidia max),
#      TAG (version label: install ...-$TAG-celer-event, results/milan0-$TAG; default v0.7.1),
#      INSTALL (install prefix as seen on the node), GRES (gpu:1), CPUS (32 logical), AFTER (job id to chain after).
# One job per node/result dir: results go to results/milan0 (the Milan0 class in run-problems.py), so
# never run two at once (use AFTER=<jobid>).
set -e
HERE=$(cd "$(dirname "$0")" && pwd)
ME=$(id -un)
NODE=${NODE:-milan0}; PARTITION=${PARTITION:-nvidia}; TIME=${TIME:-04:00:00}
LOGDIR=/home/$ME/claude/install/perf-logs   # must exist on the node (= /work/install/perf-logs here)
mkdir -p /work/install/perf-logs
# sbatch reads the script here in the container; the job finds the repo via RUN_ROOT on the node
# 32 logical CPUs = 16 physical cores (SMT); the suite uses 16 threads / 16 events, like Perlmutter
CPUS=${CPUS:-32}
exec sbatch --requeue -p "$PARTITION" -w "$NODE" --gres="${GRES:-gpu:1}" -c "$CPUS" -t "$TIME" \
  ${AFTER:+--dependency=afterany:$AFTER} \
  --chdir="$LOGDIR" -o "$LOGDIR/%x-%j.log" -J "a100-regression-celer${TAG:+-$TAG}" \
  --export=ALL${TAG:+,TAG=$TAG}${INSTALL:+,INSTALL=$INSTALL} "$HERE/run-milan0.sbatch" "$@"
