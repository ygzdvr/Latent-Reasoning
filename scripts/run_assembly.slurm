#!/bin/bash

#SBATCH --job-name=transformers
#SBATCH --output=logs/job_%j.log
#SBATCH --error=logs/job_%j.err
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8               
#SBATCH --mem=32G
#SBATCH --time=03:00:00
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

# Set default config if not provided
CONFIG_FILE=${CONFIG_FILE:-"tasks/assembly-registers-task/configs/recurrent_block_example_10x_1_loop.yaml"}

echo "Running assembly-registers-task with config: $CONFIG_FILE"
echo "Additional arguments: $@"
echo "Note: For state-tracking tasks, use scripts/run_state_tracking.slurm"

echo "========================================================="
echo "Starting Assembly Transformers Task Training..."
echo "========================================================="

# Run assembly task
srun python train.py --task assembly-registers-task --config "$CONFIG_FILE" "$@"

echo "========================================================="
echo "Training completed at: $(date)"
echo "========================================================= "