# Tasks Directory

This directory contains task-specific implementations for training and evaluating looped transformer models. Each task implements a specific learning problem or dataset.

## Task Structure Requirements

Every task must follow this standardized structure to be compatible with the main training dispatcher (`train.py`):

### Required Files

```
task-name/
├── run.py                     # Main entry point for the task
├── requirements.txt           # Task-specific dependencies
├── configs/                   # Configuration files directory
│   ├── base.yaml             # Base configuration file
│   └── *.yaml                # Additional experiment configs
└── src/                      # Source code directory
    ├── __init__.py           # Makes src a Python package
    ├── configs.py            # Configuration dataclasses
    ├── train.py              # Training logic implementation
    ├── datagen.py            # Data generation/loading
    └── utils.py              # Task-specific utilities
```

### Optional Files

```
task-name/
├── evaluate.py               # Evaluation script
├── evaluate_with_different_k.py  # For looped models evaluation
├── loop_stats.py             # Loop statistics analysis
└── utils.py                  # Additional utilities (root level)
```

## File Specifications

### 1. `run.py` (Required)
- **Purpose**: Main entry point that can be called by the training dispatcher
- **Interface**: Must accept `--config` argument for YAML configuration files
- **Responsibilities**:
  - Parse command line arguments
  - Load and merge configuration files
  - Initialize model, dataset, and training arguments
  - Call the training function

### 2. `src/configs.py` (Required)
- **Purpose**: Define configuration dataclasses for the task
- **Must Define**:
  - `DatasetArgs`: Parameters for data generation/loading
  - `TrainingArgs`: Training hyperparameters and settings
- **Integration**: Must work with `models.configs.ModelArgs` from shared models

### 3. `src/train.py` (Required)
- **Purpose**: Implement the training loop and logic
- **Interface**: Must expose a `train(model_args, dataset_args, training_args)` function
- **Responsibilities**:
  - Data loading and preprocessing
  - Model initialization (using shared model classes)
  - Training loop with logging and checkpointing
  - Evaluation during training

### 4. `src/datagen.py` (Required)
- **Purpose**: Handle data generation and loading for the task
- **Responsibilities**:
  - Generate or load task-specific datasets
  - Implement data preprocessing and tokenization
  - Provide data loaders for training and evaluation

### 5. `src/utils.py` (Required)
- **Purpose**: Task-specific utility functions
- **Common Contents**:
  - Helper functions for data processing
  - Evaluation metrics
  - Visualization utilities

### 6. `configs/base.yaml` (Required)
- **Purpose**: Default configuration for the task
- **Structure**:
  ```yaml
  model:
    # Model architecture parameters
  dataset:
    # Task-specific dataset parameters
  training:
    # Training hyperparameters
  ```

### 7. `requirements.txt` (Required)
- **Purpose**: Task-specific dependencies
- **Note**: Should include only dependencies not in the main project requirements

## Integration with Main Training System

### Dispatcher Integration
Tasks are automatically discovered by the main `train.py` dispatcher if they:
1. Have a `run.py` file in their directory
2. Are located in the `tasks/` directory
3. Follow the expected interface

### Configuration System
- Supports YAML inheritance through `imports` field
- Command-line arguments can override config file parameters
- Must use the shared `ModelArgs` for model configuration

### Shared Components
Tasks should use shared components from:
- `models/`: Model architectures (GPT, LoopedGPT, etc.)
- `models/configs.py`: Model configuration dataclasses

## Example Usage

```bash
# Through main dispatcher
python train.py --task your-task-name --config tasks/your-task-name/configs/base.yaml

# Direct execution
cd tasks/your-task-name
python run.py --config configs/base.yaml

# With parameter overrides
python run.py --config configs/base.yaml --use-wandb --batch_size 64
```

## Development Guidelines

1. **Follow the Template**: Use `template-task/` as starting point for new tasks
2. **Shared Models**: Reuse model architectures from `models/` directory
3. **Configuration**: Inherit from base configs when possible
4. **Documentation**: Include clear docstrings and configuration comments
5. **Testing**: Ensure your task works with both local and SLURM execution

## Existing Tasks

- **assembly-registers-task**: Assembly language simulation with register operations
- **template-task**: Template implementation showing required structure