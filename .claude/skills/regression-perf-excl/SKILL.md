---
name: regression-perf-excl
description: Run the Celeritas regression suite (run-problems.py, CPU + GPU problems) for a release/commit locally in the GPU-less container or on an ExCL GPU node (milan0 A100) via Slurm; use when producing results/<system> for a new tag.
---

# Celeritas regression performance on ExCL

Companion to the dune-perf `celer-optical-perf` skill (build pipeline, node map, container/node path mapping); this repo is
`/work/run/regression` (node: `/home/$USER/claude/run/regression`; `$USER` is empty in the container, use `id -un`).

## 1. Build + install the tag (container, once per tag)
Never build old tags in `/work/src`. Worktree per tag, then dune-perf's build script (builds all apps incl. celer-sim/celer-g4):
```
SHA=$(git -C /work/src rev-parse vX.Y.Z^{commit})
git -C /work/src worktree add --detach /work/build/celeritas-wt-vX.Y.Z $SHA
/work/run/dune-perf/celer-optical/build.sh cuda $SHA /work/build/celeritas-wt-vX.Y.Z --preset-source /work/src \
  --build /work/build/celeritas-release-orange-cuda-vX.Y.Z --install /work/install/celeritas-release-orange-cuda-vX.Y.Z \
  -j "$SLURM_CPUS_ON_NODE"          # else: squeue --me -h -w $(hostname -s) -o %C ; never nproc
```
ORANGE only (no VecGeom build): `run-problems.py` drops the VecGeom problems for `local` and `milan0`. Keep build/install trees; report them.
Confirm the version with `<install>/bin/celer-sim --version`.

## 2. Local CPU test (container, no GPU)
`CELER_INSTALL=/work/install/celeritas-release-orange-cuda-vX.Y.Z LOCAL_CPUS=16 python3 -I run-problems.py local testem15`
- Extra args after the system name are substring filters on problem name / geometry file. `local` = `Local` class: CPU only
  (celer-sim, celer-g4 with Celeritas, pure Geant4), 1 job of `LOCAL_CPUS` threads, results in `results/local/`.
- Run under the session's CPU binding (see dune-perf skill: `taskset`), source `celer-cuda-env.sh` first (celer-cuda view, Geant4 11.3; the install is built with OpenMP `event`, see below). `CELER_DISABLE_DEVICE=1`
  is set by the script for non-device problems (the CUDA install runs in a GPU-less container).

## 3. GPU+CPU run on milan0 (A100)
`./submit-excl.sh [filter ...]` (env: `NODE`, `PARTITION` default `nvidia` (4 h max). NEVER use `milan-long`: nvidia-partition jobs from other users preempt it (job 72340 was killed after 10 min), `TIME`, `INSTALL` as seen on the
node, `AFTER=<jobid>`). It requests one GPU and 32 logical CPUs (16 physical cores; override with `CPUS=`), logs to
`/home/$USER/claude/install/perf-logs/a100-regression-celer-<jobid>.log` (absolute path required).
- `run-milan0.sbatch` sources `celer-cuda-env.sh`, prints `nvidia-smi pmon` and `ps auvww` of any other GPU process (occupancy check: if
  another process shares the GPU, say so in the results), then runs `run-problems.py milan0`.
- `Milan0` class: 1 job, 1 GPU, `cpu_per_job` = 16 threads (`CELER_THREADS`), events = 16, as on Perlmutter. This differs from
  Perlmutter (4 jobs x 16 cores) so numbers are not directly comparable; say so.
- Results `results/milan0/` (index.json, summaries.json, per-problem dirs) are written on the node into the shared repo; one job at a
  time. `summaries.json` is written only at the end, so a timeout loses the summary (per-problem JSON stay).
- Check: `sacct -X -S today -o JobID,JobName%30,State,ExitCode,Elapsed`. Then `summarize.py`/`analyze.py`/`update-plots.py` as for other systems.
- After submit, report job id, node, log path and the core command (`python3 run-problems.py milan0 ...` + `CELER_INSTALL`).

## Build used for the regression (celer-cuda view, OpenMP event)
The regression must use the celer-cuda view (Geant4 11.3), not dunesw, and `CELERITAS_OPENMP=event` (the preset default is `track`).
Source `celer-cuda-env.sh` and `scripts/env/claude-excl.sh`, then run dune-perf `celer-optical/build.py --gpu cuda` (not `build.sh`, which sources dunesw) with
`EXTRA_CMAKE_ARGS="-DCELERITAS_OPENMP=event -DCELERITAS_USE_LArSoft=OFF -DCMAKE_MODULE_PATH=$SPACK_ENV_VIEW/share/root/cmake/modules -DCMAKE_CUDA_ARCHITECTURES=80"`.
Install: `/work/install/celeritas-release-orange-cuda-<tag>-celer-event` (A100 = sm_80; the celer-cuda preset's sm_60 would JIT).

After installing, copy the cache next to the install so the regression records it in `build-files/<system>/`
(`run-problems.py` copies `<install>/CMakeCache.txt`; installs don't contain it, and `/work/build` isn't visible on nodes):
`cp /work/build/<name>/CMakeCache.txt /work/install/<name>/`.

Requeue-safe: `submit-excl.sh` passes `--requeue`; `run-problems.py` skips problems whose `<n>.json` already exist (no `*.inp.json` failure marker) and re-summarizes them from disk. Set `CELER_FORCE_RERUN=1` (or delete `results/<system>`) to redo everything.

## Several versions in parallel
`TAG=<label> ./submit-excl.sh` runs install `celeritas-release-orange-cuda-<label>-celer-event` and writes `results/milan0-<label>` and `build-files/milan0-<label>` (via `RESULTS_TAG`), so jobs don't clobber each other. Build each version in its own worktree (`/work/build/celeritas-wt-<label>`), build dir and install. Without `TAG` it is v0.7.1 -> `results/milan0`. milan0 has two A100s: a third job queues until one is free.
