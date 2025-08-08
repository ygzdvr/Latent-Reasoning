from dataclasses import dataclass, field
from typing import Optional, List
import torch

@dataclass
class ModelArgs:
    block_size: int = 2048
    n_positions: int = 2048 
    vocab_size: int = -1
    d_model: int = 768
    n_heads: int = 12
    n_layers: int = 12
    max_len: int = 256
    rope_base: float = 1000.0 # or 10000.0
    dropout_rate: float = 0.0
    pad_token_id: int = -1
    #UT args
    max_loops: int = 8
    min_loops: int = 1  
    fixed_loops: int = 4
    use_input_injection: bool = False
    
@dataclass
class TrainingArgs:
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    batch_size: int = 64
    max_iters: int = 45000
    learning_rate: float = 12 * 1e-4
    weight_decay: float = 0.01
    beta1: float = 0.9
    beta2: float = 0.999
    grad_clip: float = 1.0
    decay_lr: bool = True
    warmup_iters: int = 1000
    lr_decay_iters: int = 45000
    min_lr: float = 0.0
    log_interval: int = 50
    eval_interval: int = 500
    eval_iters: int = 100
    seed: int = 42
    train_split: float = 0.8
    
    # WandB specific arguments
    use_wandb: bool = False
    wandb_project: str = "assembly-gpt"
    wandb_entity: Optional[str] = None
    wandb_run_name: Optional[str] = None
    wandb_tags: List[str] = field(default_factory=list)
    wandb_notes: Optional[str] = None
    
    # Experiment management
    base_exp_dir: str = "./experiments"
    exp_name: Optional[str] = None  # Will be auto-generated if None
    save_every: int = 1000  # Save checkpoint every N iterations
    keep_last_n_checkpoints: int = 5  # Keep only last N checkpoints
    save_path: Optional[str] = None