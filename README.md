# Experiments-for-Latent-Reasoning-And-Looped-Transformers
Experiments for latent reasoning and looped transformers

## Project Structure

```
├── model/                         # Shared model components
│   ├── base_model.py              # Generic transformer implementation  
│   ├── looped_model.py            # Looped transformer variants
│   ├── configs.py                 # Model specific configurations
│   └── utils.py                   # Utils for models
├── scripts/                       # SLURM and execution scripts
│   └── run_assembly.slurm         # SLURM script for assembly task
├── tasks/                         # Task-specific implementations
│   ├── assembly-registers-task/   # Assembly language simulation task
│   │   ├── src/                   # Task-specific code
│   │   ├── configs/               # Configuration files
│   │   └── run.py                 # Task entry point
│   └── state-tracking-task/       # A5 state tracking task
│       ├── src/                   # Task-specific code
│       ├── configs/               # Configuration files
│       └── run.py                 # Task entry point
└── train.py                       # Main training dispatcher
```

## Training

### Local Training

Use the root-level `train.py` script to train models on different tasks:

```bash
# Basic training with config file
python train.py --task assembly-registers-task --config tasks/assembly-registers-task/configs/arithmetic_copy_load_8.yaml

# Override parameters
python train.py --task assembly-registers-task --config tasks/assembly-registers-task/configs/base.yaml --use-wandb --batch_size 64

# Available configs
python train.py --task assembly-registers-task --config tasks/assembly-registers-task/configs/eight_step.yaml
python train.py --task assembly-registers-task --config tasks/assembly-registers-task/configs/sixteen_step_8_layers.yaml
```

### SLURM/HPC Training

For HPC or similar SLURM environments:

```bash
# Basic SLURM job with default config
sbatch scripts/run_assembly.slurm

# With custom config
CONFIG_FILE="tasks/assembly-registers-task/configs/base.yaml" sbatch scripts/run_assembly.slurm

# With additional training arguments
sbatch scripts/run_assembly.slurm --use-wandb --batch_size 64

# Both custom config and additional args
CONFIG_FILE="tasks/assembly-registers-task/configs/sixteen_step_8_layers.yaml" sbatch scripts/run_assembly.slurm --use-wandb --wandb-project my-experiment
```

### Direct Task Execution (Alternative)

You can also run tasks directly from their directories:

```bash
cd tasks/assembly-registers-task
python run.py --config configs/arithmetic_copy_load_8.yaml
```

## Notes

- If you face any issues with parallel datagen, please consult the note on `torch.multiprocessing` in `tasks/assembly-registers-task/src/train.py` to make it work on your setup.
- All task configurations are stored in their respective `configs/` directories.
- The shared `model/` directory contains reusable components that can be used across different tasks.
