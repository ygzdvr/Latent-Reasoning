# State Tracking Task

This task implements state tracking models for group sequence prediction using the looped transformer architecture.

## Configuration

The task uses YAML-based configuration with inheritance support, similar to the assembly-registers-task.

### Configuration Files

- `configs/base.yaml`: Base configuration with default parameters
- `configs/looped_example.yaml`: Example configuration for looped model training

### Usage

Basic training with configuration file:
```bash
python run.py --config configs/base.yaml
```

Training with looped model:
```bash
python run.py --config configs/looped_example.yaml
```

Override specific parameters:
```bash
python run.py --config configs/base.yaml --epochs 100 --lr 0.001 --batch-size 64
```

### Configuration Structure

The YAML files support three main sections:

- `model`: Model architecture parameters (d_model, n_heads, n_layers, looped model settings)
- `dataset`: Dataset parameters (group, k, train_size, max_samples)
- `training`: Training parameters (epochs, lr, batch_size, scheduler settings)

### Looped Model Parameters

For looped models, specify:
- `model_type: "LoopedGPT"`
- `k`: Number of iterations through the looped layers
- `loop_start_layer`: Start layer for looping (default: 3)
- `loop_end_layer`: End layer for looping (default: 9) 
- `adapter_init_identity`: Whether to initialize adapter as identity (default: false)

## Data Generation

Generate group sequence data:
```bash
# Generate Z3 (cyclic group) data
python -m src.datagen main --group Z3 --k 10 --samples 10000

# Generate A5 (alternating group) data  
python -m src.datagen main --group A5 --k 8 --samples 50000

# Generate S4 (symmetric group) data
python -m src.datagen main --group S4 --k 6 --samples 25000
```

Available groups:
- **Cyclic groups**: Z3, Z4, Z5, Z6, ...
- **Symmetric groups**: S3, S4, S5, S6, ...
- **Alternating groups**: A3, A4, A5, A6, ...

### A5 Task Details

The A5 (alternating group on 5 elements) task is particularly challenging:
- Group size: 60 elements
- Non-abelian structure requires sophisticated reasoning
- Good test case for looped models vs. standard transformers

## SLURM Usage

Submit A5 training jobs to SLURM:

```bash
# Submit looped model job for A5 (2 recurrences)
CONFIG_FILE="tasks/state-tracking-task/configs/A5_looped_2recur.yaml" sbatch scripts/run_state_tracking.slurm

# Submit baseline model job for A5
CONFIG_FILE="tasks/state-tracking-task/configs/A5_baseline.yaml" sbatch scripts/run_state_tracking.slurm

# Submit other A5 looped variants
CONFIG_FILE="tasks/state-tracking-task/configs/A5_looped_0recur.yaml" sbatch scripts/run_state_tracking.slurm
CONFIG_FILE="tasks/state-tracking-task/configs/A5_looped_1recur.yaml" sbatch scripts/run_state_tracking.slurm
CONFIG_FILE="tasks/state-tracking-task/configs/A5_looped_3recur.yaml" sbatch scripts/run_state_tracking.slurm

# Submit with additional arguments
sbatch scripts/run_state_tracking.slurm --epochs 300 --lr 0.0003
```

## Training Functions

The task provides multiple training functions:
- `train_with_config()`: Uses configuration dataclasses (recommended)
- `train_looped()`: Direct function with parameters
- Other model types: `train_trns()`, `train_mamba()`, `train_s4()`, etc.

## A5 Experiment Configurations

Multiple configurations are provided for A5 comparison:

### Looped Model Variants:
- **A5_looped_0recur.yaml**: Looped model with 0 recurrences (baseline comparison)
- **A5_looped_1recur.yaml**: Looped model with 1 recurrence
- **A5_looped_2recur.yaml**: Looped model with 2 recurrences  
- **A5_looped_3recur.yaml**: Looped model with 3 recurrences

### Standard Transformer:
- **A5_baseline.yaml**: Standard transformer with 24 layers for capacity comparison

All looped models use:
- 12 base layers with loop layers 3-9
- 512 d_model, 8 heads
- Adapter initialized as identity
- k=10 sequence length, 50k samples

The baseline uses 24 layers with 256 d_model for similar parameter count.