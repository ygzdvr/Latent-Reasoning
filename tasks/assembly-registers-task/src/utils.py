############################################################################
# Utility functions for the assembly language
############################################################################

import os
import json
import sys
from datetime import datetime
from dataclasses import asdict
from typing import Dict, Any, Optional

# PyTorch imports
import torch
import torch.optim as optim

# Third-party imports
import wandb

# Add the root directory to sys.path to enable absolute imports
sys.path.append(os.path.join(os.path.dirname(__file__), '..', '..', '..'))

# Import from models directory
from models.base_model import GPT
from models.configs import ModelArgs
from src.configs import TrainingArgs, DatasetArgs


def create_experiment_directory(model_cfg: ModelArgs, train_cfg: TrainingArgs) -> str:
    """
    Create experiment directory with format: time_layers-num_heads-num_model-dim_seq-len
    Returns the full path to the experiment directory.
    """
    # Get current timestamp
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    
    # Create experiment name
    if train_cfg.exp_name is None:
        exp_name = f"{timestamp}_layers-{model_cfg.n_layers}_heads-{model_cfg.n_heads}_model-dim-{model_cfg.d_model}_seq-len-{model_cfg.max_len}"
    else:
        exp_name = f"{timestamp}_{train_cfg.exp_name}"
    
    # Create full experiment directory path
    exp_dir = os.path.join(train_cfg.base_exp_dir, exp_name)
    
    # Create directories
    os.makedirs(exp_dir, exist_ok=True)
    os.makedirs(os.path.join(exp_dir, "checkpoints"), exist_ok=True)
    os.makedirs(os.path.join(exp_dir, "config"), exist_ok=True)
    
    print(f"Created experiment directory: {exp_dir}")
    return exp_dir


def save_experiment_config(exp_dir: str, model_cfg: ModelArgs, data_cfg: DatasetArgs, train_cfg: TrainingArgs):
    """Save all configuration files to the experiment directory."""
    config_dir = os.path.join(exp_dir, "config")
    
    # Save model config
    with open(os.path.join(config_dir, "model_config.json"), "w") as f:
        json.dump(asdict(model_cfg), f, indent=2)
    
    # Save training config
    train_config_dict = asdict(train_cfg)
    with open(os.path.join(config_dir, "train_config.json"), "w") as f:
        json.dump(train_config_dict, f, indent=2)
    
    # Save data config
    with open(os.path.join(config_dir, "data_config.json"), "w") as f:
        json.dump(asdict(data_cfg), f, indent=2)
    
    print(f"Saved configuration files to {config_dir}")


def launch_wandb_run(model_cfg: ModelArgs, data_cfg: DatasetArgs, train_cfg: TrainingArgs, exp_dir: str) -> Optional[str]:
    """
    Launch WandB run if enabled.
    Returns the WandB run name if successful, None otherwise.
    """
    if not train_cfg.use_wandb:
        return None
    
    # Combine all configs for logging
    wandb_config = {
        "model": asdict(model_cfg),
        "training": asdict(train_cfg),
        "data": asdict(data_cfg),
        "experiment_dir": exp_dir
    }
    
    # Generate run name if not provided
    if train_cfg.wandb_run_name is None:
        run_name = f"layers-{model_cfg.n_layers}_heads-{model_cfg.n_heads}_dim-{model_cfg.d_model}"
    else:
        run_name = train_cfg.wandb_run_name
    
    try:
        wandb.init(
            project=train_cfg.wandb_project,
            entity=train_cfg.wandb_entity,
            name=run_name,
            tags=train_cfg.wandb_tags,
            notes=train_cfg.wandb_notes,
            config=wandb_config
        )
        print(f"WandB run initialized: {wandb.run.name}")
        return wandb.run.name
    except Exception as e:
        print(f"Failed to initialize WandB: {e}")
        return None


def save_checkpoint(model, optimizer: optim.Optimizer, model_cfg: ModelArgs, 
                   iteration: int, metrics: Dict[str, float], exp_dir: str,
                   is_best: bool = False, train_cfg: TrainingArgs = None):
    """Save model checkpoint."""
    checkpoint_dir = os.path.join(exp_dir, "checkpoints")
    
    # Create checkpoint data
    checkpoint_data = {
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'model_config': asdict(model_cfg),
        'iteration': iteration,
        'metrics': metrics,
        'timestamp': datetime.now().isoformat()
    }
    
    # Save regular checkpoint
    if iteration % train_cfg.save_every == 0:
        checkpoint_path = os.path.join(checkpoint_dir, f"checkpoint_{iteration:06d}.pth")
        torch.save(checkpoint_data, checkpoint_path)
        print(f"Saved checkpoint: {checkpoint_path}")
        
        # Clean up old checkpoints
        cleanup_old_checkpoints(checkpoint_dir, train_cfg.keep_last_n_checkpoints)
    
    # Save best model
    if is_best:
        best_path = os.path.join(checkpoint_dir, "best_model.pth")
        torch.save(checkpoint_data, best_path)
        print(f"Saved best model: {best_path}")
    
    # Save latest model (always keep the most recent)
    latest_path = os.path.join(checkpoint_dir, "latest_model.pth")
    torch.save(checkpoint_data, latest_path)


def cleanup_old_checkpoints(checkpoint_dir: str, keep_last_n: int):
    """Keep only the last N checkpoints."""
    import glob
    
    # Get all checkpoint files
    checkpoint_files = glob.glob(os.path.join(checkpoint_dir, "checkpoint_*.pth"))
    
    # Sort by modification time (oldest first)
    checkpoint_files.sort(key=os.path.getmtime)
    
    # Remove old checkpoints if we have more than keep_last_n
    if len(checkpoint_files) > keep_last_n:
        files_to_remove = checkpoint_files[:-keep_last_n]
        for file_path in files_to_remove:
            try:
                os.remove(file_path)
                print(f"Removed old checkpoint: {os.path.basename(file_path)}")
            except OSError as e:
                print(f"Error removing {file_path}: {e}")