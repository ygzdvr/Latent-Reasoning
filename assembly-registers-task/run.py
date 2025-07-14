# Standard library imports
import os
import json
import math
import time
import random
import argparse
import glob
from datetime import datetime
from dataclasses import dataclass, field, asdict
from typing import Dict, List, Optional, Tuple, Any

# PyTorch imports
import torch
import torch.multiprocessing as mp
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.utils.data import DataLoader, random_split, Dataset

# Third-party imports
import einops
import wandb

# Local imports (your custom modules)
from src.datagen import AssemblyDataset, AssemblySimulator, AssemblyTokenizer, PadCollate
from src.model import GPT, ModelArgs
from src.new_train import *
from src.exp_helpers import *


@dataclass
class TrainingArgs:
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    batch_size: int = 64
    max_iters: int = 100
    learning_rate: float = 3e-4
    weight_decay: float = 0.01
    beta1: float = 0.9
    beta2: float = 0.999
    grad_clip: float = 1.0
    decay_lr: bool = True
    warmup_iters: int = 1000
    lr_decay_iters: int = 15000
    min_lr: float = 3e-5
    log_interval: int = 50
    eval_interval: int = 500
    eval_iters: int = 100
    seed: int = 42
    train_split: float = 0.9
    
    # WandB specific arguments
    use_wandb: bool = False
    wandb_project: str = "assembly-gpt"
    wandb_entity: Optional[str] = None
    wandb_run_name: Optional[str] = None
    wandb_tags: List[str] = field(default_factory=list)
    wandb_notes: Optional[str] = None
    
    # Experiment management
    base_exp_dir: str = "/user/jalal.naghiyev/u13581/disk_space/looped_exp"
    exp_name: Optional[str] = None  # Will be auto-generated if None
    save_every: int = 10  # Save checkpoint every N iterations
    keep_last_n_checkpoints: int = 5  # Keep only last N checkpoints
    save_path: Optional[str] = None
    
    @classmethod
    def create_for_experiment(cls, config_name: str, args) -> 'TrainingArgs':
        """Create a TrainingArgs instance configured for a specific experiment."""
        # Common parameters
        d_model = 768
        n_heads = 12
        n_layers = 12
        batch_size = 256
        max_iters = 10000
        eval_interval = 100
        log_interval = 50
        learning_rate = 1e-3
        final_learning_rate = 1e-5
        max_len = 512
        warmup_iters = 1000
        
        # Experiment-specific save paths
        save_paths = {
            'quick_test': "assembly_gpt_final.pth",
            'arithmetic': "/user/jalal.naghiyev/u13581/disk_space/looped/arithmetic_gpt.pth",
            'loops': "/user/jalal.naghiyev/u13581/disk_space/looped/loops_gpt.pth",
            'eight_step': "eight_step_gpt.pth",
            'eight_step_6_layers': 'eight_step_6_layers_gpt.pth',
            'sixteen_step': 'sixteen_step_gpt.pth',
            'sixteen_step_24_layers': 'sixteen_step_24_layers_gpt.pth'
        }
        
        # Experiment-specific learning rates
        lr_overrides = {
            'quick_test': 5e-4
        }
        
        # Create the training args
        training_args = cls(
            batch_size=batch_size,
            max_iters=max_iters,
            lr_decay_iters=max_iters,
            learning_rate=lr_overrides.get(config_name, learning_rate),
            min_lr=final_learning_rate,
            warmup_iters=warmup_iters,
            log_interval=log_interval,
            eval_interval=eval_interval,
            use_wandb=args.use_wandb,
            wandb_project=args.wandb_project,
            wandb_entity=args.wandb_entity,
            wandb_run_name=args.wandb_run_name,
            wandb_tags=args.wandb_tags + [config_name],
            wandb_notes=args.wandb_notes,
            save_path=args.save_path or save_paths.get(config_name, f"{config_name}_gpt.pth"),
            device=args.device or ("cuda" if torch.cuda.is_available() else "cpu")
        )
        
        return training_args


if __name__ == '__main__':
    try:
        mp.set_sharing_strategy('file_system')
    except RuntimeError:
        pass

    parser = argparse.ArgumentParser(description="Train a GPT model on a synthetic assembly language.")
    parser.add_argument('--config', type=str, default='quick_test', choices=['quick_test', 
                                                                             'arithmetic', 
                                                                             'loops', 
                                                                             'eight_step',
                                                                             'eight_step_6_layers',
                                                                             'sixteen_step',
                                                                             'sixteen_step_24_layers'], 
                       help='Which configuration to run.')
    parser.add_argument('--use-wandb', action='store_true', help='Enable Weights & Biases logging.')
    parser.add_argument('--wandb-project', type=str, default='assembly-gpt', help='WandB project name.')
    parser.add_argument('--wandb-entity', type=str, default=None, help='WandB entity/username.')
    parser.add_argument('--wandb-run-name', type=str, default=None, help='WandB run name.')
    parser.add_argument('--wandb-tags', nargs='*', default=[], help='WandB tags for the run.')
    parser.add_argument('--wandb-notes', type=str, default=None, help='WandB notes for the run.')
    parser.add_argument('--save-path', type=str, default=None, help='Path to save the trained model.')
    parser.add_argument('--device', type=str, default=None, help='Device to use (cuda, cpu, or specific GPU like cuda:0).')
    
    args = parser.parse_args()

    num_samples = 10 ** 6

    data_configs = {
        'quick_test': {"num_registers": 2, "modulus": 8, "max_program_len": 8, "max_exec_steps": 2, "num_samples": num_samples, "max_loops": 0, "max_nesting_depth": 0, "mode": "state_by_state", "include_initial_state": True, "enable_add_sub": True, "enable_cp": True, "enable_load": True, "enable_loops": False, "seed": 42},
        'arithmetic': {"num_registers": 4, "modulus": 16, "max_program_len": 8, "max_exec_steps": 20, "num_samples": num_samples, "max_loops": 0, "max_nesting_depth": 0, "mode": "direct_to_final", "include_initial_state": True, "enable_add_sub": True, "enable_cp": True, "enable_load": True, "enable_loops": False, "seed": 42},
        'loops': {"num_registers": 4, "modulus": 16, "max_program_len": 15, "max_exec_steps": 20, "num_samples": num_samples, "max_loops": 4, "max_nesting_depth": 2, "mode": "state_by_state", "include_initial_state": True, "enable_add_sub": True, "enable_cp": True, "enable_load": True, "enable_loops": True, "seed": 42},
        'sixteen_step': {"num_registers": 4, "modulus": 7, "max_program_len": 16, "max_exec_steps": 16, "num_samples": num_samples, "max_loops": 0, "max_nesting_depth": 0, "mode": "state_by_state", "include_initial_state": True, "enable_add_sub": True, "enable_cp": True, "enable_load": False, "enable_loops": False, "seed": 42},
        'eight_step': {"num_registers": 4, "modulus": 7, "max_program_len": 8, "max_exec_steps": 8, "num_samples": num_samples, "max_loops": 0, "max_nesting_depth": 0, "mode": "state_by_state", "include_initial_state": True, "enable_add_sub": True, "enable_cp": True, "enable_load": False, "enable_loops": False, "seed": 42},
        'eight_step_6_layers': {"num_registers": 4, "modulus": 7, "max_program_len": 8, "max_exec_steps": 8, "num_samples": num_samples, "max_loops": 0, "max_nesting_depth": 0, "mode": "state_by_state", "include_initial_state": True, "enable_add_sub": True, "enable_cp": True, "enable_load": False, "enable_loops": False, "seed": 42},
        'sixteen_step_24_layers': {"num_registers": 4, "modulus": 7, "max_program_len": 16, "max_exec_steps": 16, "num_samples": num_samples, "max_loops": 0, "max_nesting_depth": 0, "mode": "state_by_state", "include_initial_state": True, "enable_add_sub": True, "enable_cp": True, "enable_load": False, "enable_loops": False, "seed": 42}
    }
    
    d_model = 768
    n_heads = 12
    n_layers = 12
    max_len = 512
    
    model_configs = {
        'quick_test': ModelArgs(d_model=d_model, n_heads=n_heads, n_layers=n_layers, max_len=max_len),
        'arithmetic': ModelArgs(d_model=d_model, n_heads=n_heads, n_layers=n_layers, max_len=max_len),
        'loops': ModelArgs(d_model=d_model, n_heads=n_heads, n_layers=8, max_len=max_len),
        'eight_step': ModelArgs(d_model=d_model, n_heads=n_heads, n_layers=n_layers, max_len=max_len),
        'eight_step_6_layers': ModelArgs(d_model=d_model, n_heads=n_heads, n_layers=6, max_len=128),
        'sixteen_step': ModelArgs(d_model=d_model, n_heads=n_heads, n_layers=n_layers, max_len=max_len),
        'sixteen_step_24_layers': ModelArgs(d_model=d_model, n_heads=n_heads, n_layers=24, max_len=max_len)
    }

    print(f"Running with configuration: {args.config}")
    if args.use_wandb:
        print(f"WandB logging enabled. Project: {args.wandb_project}")
    
    # Check CUDA availability and print device info
    if torch.cuda.is_available():
        print(f"CUDA available: {torch.cuda.device_count()} GPU(s)")
        for i in range(torch.cuda.device_count()):
            print(f"  GPU {i}: {torch.cuda.get_device_name(i)}")
    else:
        print("CUDA not available, will use CPU")
    
    # Create training configuration using the single TrainingArgs class
    training_config = TrainingArgs.create_for_experiment(args.config, args)
    print(f"Using device: {training_config.device}")
    
    model, final_metrics = train(model_configs[args.config], data_configs[args.config], training_config)