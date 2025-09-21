# Assembly Registers Task

This task implements assembly language simulation for evaluating looped transformer architectures on sequential reasoning tasks. Models learn to predict register states after executing simple assembly programs.

## Overview

The assembly registers task involves:
- **Programs**: Sequences of assembly-like operations (arithmetic, copy, load)
- **Registers**: Fixed number of registers with modular arithmetic 
- **Execution**: Step-by-step or direct-to-final prediction modes
- **Reasoning**: Models must track state changes through multiple operations

## Configuration

The task uses YAML-based configuration with inheritance support via the `imports` field.

### Configuration Files

- `configs/base.yaml`: Base configuration with default parameters
- `configs/recurrent_block_example.yaml`: Example looped model configuration
- `configs/arithmetic_copy_load_*.yaml`: Configurations for different modulus values
- `configs/sixteen_*.yaml`: 16-step execution configurations for different layer counts
- `configs/eight_*.yaml`: 8-step execution configurations

### Usage

Basic training with configuration file:
```bash
# From repository root
python train.py --task assembly-registers-task --config tasks/assembly-registers-task/configs/base.yaml

# From task directory
cd tasks/assembly-registers-task
python run.py --config configs/base.yaml
```

Training with looped model:
```bash
python run.py --config configs/recurrent_block_example.yaml
```

Override specific parameters:
```bash
python run.py --config configs/base.yaml --batch_size 64 --learning_rate 0.001
```

### Configuration Structure

The YAML files support three main sections:

- `model`: Model architecture parameters (d_model, n_heads, n_layers, looped model settings)
- `dataset`: Assembly program generation parameters
- `training`: Training parameters (batch_size, learning_rate, optimization settings)

### Dataset Parameters

Key dataset configuration options:

- `num_registers`: Number of registers (default: 4)
- `modulus`: Arithmetic modulus (default: 16)
- `max_program_len`: Maximum program length (default: 16)
- `max_exec_steps`: Maximum execution steps (default: 20)
- `mode`: Execution mode - `"direct_to_final"` or `"step_by_step"`
- `include_initial_state`: Whether to include initial register state
- `enable_add_sub`: Enable ADD/SUB operations
- `enable_cp`: Enable COPY operations  
- `enable_load`: Enable LOAD operations
- `enable_loops`: Enable loop constructs (experimental)

### Looped Model Parameters

For looped models, specify:
- `model_type: "LoopedGPT"`
- `k`: Number of loop iterations
- `loop_start_layer`: Start layer for looping (e.g., 4)
- `loop_end_layer`: End layer for looping (e.g., 12)
- `adapter_init_identity`: Whether to initialize adapter as identity

## Assembly Operations

The task supports several assembly operations:

### Arithmetic Operations
- `ADD r1 r2`: r1 = (r1 + r2) % modulus
- `SUB r1 r2`: r1 = (r1 - r2) % modulus

### Data Movement
- `CP r1 r2`: r1 = r2 (copy register value)
- `LOAD r1 val`: r1 = val (load immediate value)

### Control Flow (Experimental)
- `LOOP n`: Begin loop with n iterations
- `END`: End loop block

## Execution Modes

### Direct-to-Final Mode
- Input: Initial registers + program
- Output: Final register state
- Faster training, tests end-to-end reasoning

### Step-by-Step Mode  
- Input: Current registers + next operation
- Output: Next register state
- Detailed execution trace, tests intermediate reasoning

## Data Generation

Generate assembly program datasets:

```bash
# Generate basic dataset (4 registers, modulus 16)
python -m src.datagen --num_registers 4 --modulus 16 --max_program_len 8 --num_samples 100000

# Generate with loops enabled
python -m src.datagen --enable_loops --max_loops 2 --max_nesting_depth 1

# Generate step-by-step execution data
python -m src.datagen --mode step_by_step --max_exec_steps 32
```

## Example Configurations

### Basic Standard Transformer
```yaml
# configs/base.yaml
model:
  d_model: 768
  n_heads: 12
  n_layers: 12

dataset:
  num_registers: 4
  modulus: 16
  mode: "direct_to_final"
```

### Looped Model Example
```yaml
# configs/recurrent_block_example.yaml
imports:
  - base.yaml

model:
  model_type: "LoopedGPT"
  n_layers: 20
  loop_start_layer: 4
  loop_end_layer: 12
  k: 16
  adapter_init_identity: true
```

## SLURM Usage

Submit assembly training jobs to SLURM:

```bash
# Default SLURM job
sbatch scripts/run_assembly.slurm

# With custom config
CONFIG_FILE="tasks/assembly-registers-task/configs/recurrent_block_example.yaml" sbatch scripts/run_assembly.slurm

# With additional arguments
sbatch scripts/run_assembly.slurm --use-wandb --wandb-project my-assembly-experiment
```

## Pre-configured Experiments

### Modulus Scaling Experiments
- `arithmetic_copy_load_8.yaml`: Modulus 8
- `arithmetic_copy_load_16.yaml`: Modulus 16  
- `arithmetic_copy_load_64.yaml`: Modulus 64
- `arithmetic_copy_load_128.yaml`: Modulus 128

### Layer Scaling Experiments
- `sixteen_direct_4_layers.yaml`: 4-layer model
- `sixteen_direct_8_layers.yaml`: 8-layer model
- `sixteen_direct_12_layers.yaml`: 12-layer model
- `sixteen_direct_16_layers.yaml`: 16-layer model
- `sixteen_direct_24_layers.yaml`: 24-layer model

### Looped Model Variations
- `recurrent_block_example.yaml`: 20 layers, loops 4-12, k=16
- `recurrent_block_example_2.yaml`: Alternative configuration
- `recurrent_block_example_10x.yaml`: 10x loop iterations
- `recurrent_block_example_10x_1_loop.yaml`: Single loop iteration

## Training Functions

The task provides multiple training interfaces:
- `train_with_config()`: Uses configuration dataclasses (recommended)
- `train()`: Direct function with parameters
- Integration with repository-wide training dispatcher

## Evaluation

Evaluate trained models:

```bash
# Basic evaluation
python evaluate.py --config configs/your_config.yaml --checkpoint_path path/to/checkpoint.pt

# Evaluate on different program lengths
python evaluate.py --config configs/base.yaml --checkpoint_path checkpoint.pt --max_program_len 32

# Evaluate looped model with different k values
python evaluate_with_different_k.py --config configs/recurrent_block_example.yaml --checkpoint_path checkpoint.pt --k-values 8 16 24 32
```

## Research Applications

This task is designed to study:
- **Sequential Reasoning**: Multi-step logical operations
- **State Tracking**: Maintaining register values across operations
- **Compositional Learning**: Combining simple operations into complex programs
- **Looped Architectures**: Comparing recurrent computation vs. depth
- **Length Generalization**: Performance on longer programs than training data