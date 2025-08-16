from dataclasses import dataclass, field
from typing import Optional, List, Any, Dict, Union, Callable
import torch

@dataclass
class ModelArgs:

    model_type: str = "GPT" # can be GPT or LoopedGPT

    # generic parameters
    vocab_size: int = -1
    d_model: int = 768
    n_heads: int = 12
    n_layers: int = 12
    max_len: int = 256
    rope_base: float = 1000.0
    dropout_rate: float = 0.0
    pad_token_id: int = -1

    # parameters for the looped model
    loop_start_layer: Optional[int] = None
    loop_end_layer: Optional[int] = None
    k: Optional[Union[int, Callable[[], int]]] = None
    adapter_init_identity: bool = False
    
    # Allow for additional, arbitrary arguments
    extra: Dict[str, Any] = field(default_factory=dict)

@dataclass
class DatasetArgs:
    num_registers: int = 4
    modulus: int = 16
    max_program_len: int = 16
    max_exec_steps: int = 20
    num_samples: int = 1000000
    max_loops: int = 0
    max_nesting_depth: int = 0
    mode: str = "direct_to_final"
    include_initial_state: bool = True
    enable_add_sub: bool = True
    enable_cp: bool = True
    enable_load: bool = True
    enable_loops: bool = False
    seed: int = 42

    # Allow for additional, arbitrary arguments
    extra: Dict[str, Any] = field(default_factory=dict)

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
    train_split: float = 0.9
    lr_mode: str = "constant"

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
    
    # Allow for additional, arbitrary arguments
    extra: Dict[str, Any] = field(default_factory=dict)
