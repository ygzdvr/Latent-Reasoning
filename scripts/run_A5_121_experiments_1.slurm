#!/bin/bash

#SBATCH --job-name=A5-121-experiments
#SBATCH --output=logs/A5_121_job_%j.log
#SBATCH --error=logs/A5_121_job_%j.err
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8               
#SBATCH --mem=32G
#SBATCH --time=24:00:00
#SBATCH --gres=gpu:1
#SBATCH --mail-type=ALL
#SBATCH --mail-user=hd0216@princeton.edu

# Debugging flags (optional)
export NCCL_DEBUG=WARN
export PYTHONFAULTHANDLER=1
export CUDA_LAUNCH_BLOCKING=0
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"

# Make PyTorch see CUDA
export CUDA_VISIBLE_DEVICES=0
# Force PyTorch to use CUDA and enable Flash Attention
export TORCH_USE_CUDA_DSA=1
export CUDA_DEVICE_MAX_CONNECTIONS=1

# Environment setup 
module purge
module load cudatoolkit/12.8
module load gcc-toolset/14

# Print GPU information
echo "==================== GPU Information ===================="
nvidia-smi
echo "========================================================="

# Print job information
echo "==================== Job Information ===================="
echo "Job ID: $SLURM_JOB_ID"
echo "Job Name: $SLURM_JOB_NAME"
echo "Node(s): $SLURM_JOB_NODELIST"
echo "Number of nodes: $SLURM_JOB_NUM_NODES"
echo "Number of tasks: $SLURM_NTASKS"
echo "Number of GPUs: $SLURM_GPUS_ON_NODE"
echo "Start time: $(date)"
echo "Working directory: $(pwd)"
echo "========================================================="

# Create logs directory if it doesn't exist
mkdir -p logs

source .venv/bin/activate
uv sync --all-extras

echo "========================================================="
echo "Starting A5 1-2-1 Architecture Experiments..."
echo "========================================================="

# Run all 1-2-1 experiments sequentially
echo "Running A5 1-2-1 with 1 loop..."
srun python train.py --task state-tracking-task --config "tasks/state-tracking-task/configs/A5_121_1loop.yaml" "$@"

#echo "Running A5 1-2-1 with 2 loops..."
#srun python train.py --task state-tracking-task --config "tasks/state-tracking-task/configs/A5_121_2loops.yaml" "$@"

#echo "Running A5 1-2-1 with 3 loops..."
#srun python train.py --task state-tracking-task --config "tasks/state-tracking-task/configs/A5_121_3loops.yaml" "$@"

#echo "Running A5 1-2-1 with 4 loops..."
#srun python train.py --task state-tracking-task --config "tasks/state-tracking-task/configs/A5_121_4loops.yaml" "$@"

#echo "Running A5 1-2-1 with 5 loops..."
#srun python train.py --task state-tracking-task --config "tasks/state-tracking-task/configs/A5_121_5loops.yaml" "$@"

echo "========================================================="
echo " A5 1-2-1 experiment with 1 loop completed at: $(date)"
echo "========================================================= "