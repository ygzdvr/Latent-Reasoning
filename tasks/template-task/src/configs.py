"""Configuration dataclasses for template task."""

from dataclasses import dataclass, field
from typing import Optional, List, Any
import torch


@dataclass
class DatasetArgs:
    """Configuration for template task dataset generation and loading."""
    
    # Dataset size parameters
    num_samples: int = 100000
    train_split: float = 0.9
    
    # Task-specific parameters (customize for your task)
    sequence_length: int = 64
    vocab_size: int = 1000
    
    # Data generation parameters
    seed: int = 42
    
    def __post_init__(self):
        """Validate configuration parameters."""
        pass


@dataclass  
class TrainingArgs:
    """Configuration for training parameters and settings."""
    
    # Optimization parameters
    batch_size: int = 32
    max_iters: int = 5000
    learning_rate: float = 0.0012
    weight_decay: float = 0.01
    beta1: float = 0.9
    beta2: float = 0.95
    grad_clip: float = 1.0
    
    # Learning rate schedule
    decay_lr: bool = False
    warmup_iters: int = 1000
    lr_decay_iters: int = 0
    min_lr: float = 0.00001
    
    # Logging and evaluation
    log_interval: int = 10
    eval_interval: int = 250
    eval_iters: int = 200
    
    # WandB configuration
    use_wandb: bool = False
    wandb_project: str = "template-task"
    wandb_entity: Optional[str] = None
    wandb_run_name: Optional[str] = None
    wandb_tags: List[str] = field(default_factory=list)
    wandb_notes: Optional[str] = None
    
    # Checkpointing
    base_exp_dir: str = "./experiments"
    exp_name: Optional[str] = None
    save_path: Optional[str] = None
    save_every: int = 1000
    keep_last_n_checkpoints: int = 5
    
    # Device configuration
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    
    def __post_init__(self):
        """Validate and set up configuration."""
        pass