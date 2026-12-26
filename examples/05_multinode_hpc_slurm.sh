#!/usr/bin/env bash
# ==============================================================================
# Example 05: Multi-Node HPC Slurm Launch Recipes (`MPI` & Zero-Dependency `TCP`)
# ==============================================================================
#SBATCH --job-name=gmd-multinode
#SBATCH --partition=gpu
#SBATCH --nodes=4
#SBATCH --ntasks-per-node=4
#SBATCH --gpus-per-task=1
#SBATCH --cpus-per-task=8
#SBATCH --time=02:00:00

set -euo pipefail
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"

# ------------------------------------------------------------------------------
# Recipe A: Zero-Python Multi-Node 3D Brick Spatial Domain Decomposition (MPI)
#   - Automatically factorizes 16 GPUs into minimal-surface 3D bricks (e.g. 2x2x4)
#   - For L-layer message-passing GNNs (MACE-2L, NequIP), add `--halo-layers 2`
# ------------------------------------------------------------------------------
srun gmd run examples/02_multistage_workflow.toml \
  --dist mpi \
  --dd-grid 0,0,0 \
  --halo-layers 1

# ------------------------------------------------------------------------------
# Recipe B: Zero-Dependency POSIX TCP Backend (when no MPI library is installed)
# ------------------------------------------------------------------------------
# MASTER_ADDR="$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n 1)"
# export MASTER_ADDR MASTER_PORT=29500
# srun bash -lc '
#   export WORLD_SIZE="$SLURM_NTASKS"
#   export RANK="$SLURM_PROCID"
#   export LOCAL_RANK="$SLURM_LOCALID"
#   exec gmd run examples/02_multistage_workflow.toml --dist tcp --dd-grid 0,0,0
# '

# ------------------------------------------------------------------------------
# Recipe C: 2D Orthogonal `Replica x Spatial` Python Launch (e.g. 4 walkers x 4 GPUs)
# ------------------------------------------------------------------------------
# srun python -c '
# import generativemd as gmd
# with gmd.DistributedContext.init("mpi") as world:
#     rep_comm, spa_comm = world.split_2d(n_replicas=4)
#     if world.rank == 0:
#         print(f"World={world.size} -> {rep_comm.size} replicas x {spa_comm.size} spatial GPUs")
# '
