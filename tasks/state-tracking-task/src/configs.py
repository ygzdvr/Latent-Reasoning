from dataclasses import dataclass, field
from typing import Optional, Any, Dict, Union, Callable, Literal
from pathlib import Path

import torch

TASK_ROOT = Path(__file__).parent.parent

@dataclass
class ModelArgs:
    model_type: str = "GPT"  # can be GPT or LoopedGPT

    # Generic parameters
    vocab_size: int = -1
    d_model: int = 768
    n_heads: int = 12
    n_layers: int = 12
    max_len: int = 256
    rope_base: float = 1000.0
    dropout_rate: float = 0.0
    pad_token_id: int = -1
    
    # --- New Architectural Parameters ---
    block_type: Literal["pre-norm", "post-norm", "sandwich"] = "pre-norm"
    norm_class_name: Literal["LayerNorm", "RMSNorm"] = "RMSNorm"
    norm_eps: float = 1e-5

    # Parameters for the LoopedGPT model
    loop_start_layer: Optional[int] = None
    loop_end_layer: Optional[int] = None
    
    # Recurrence sampling parameters
    sampling_scheme: str = "poisson-unbounded" # "fixed", "simple", "poisson-unbounded"
    mean_recurrence: int = 8      # Expected total number of iterations
    mean_backprop_depth: int = 4  # Expected number of steps to backprop through (k)
    
    # Recurrence mechanism parameters
    injection_type: Literal["add", "linear"] = "linear"
    state_init: Literal["static", "zero", "normal"] = "static"
    embed_step: bool = False  # Whether to provide step information via a time embedder
    intermediate_noise_injection: float = 0.0 # Amount of noise to add each step
    
    # The 'k' parameter is now managed by the sampling scheme and is kept for compatibility
    k: Optional[Union[int, Callable[[], int]]] = None
    
    # Allow for additional, arbitrary arguments
    extra: Dict[str, Any] = field(default_factory=dict)


@dataclass
class DatasetArgs:
    """Dataset configuration arguments."""
    group: str = "Z3"
    k: int = 10  # Data parameter
    data_dir: Path = TASK_ROOT / "data"
    strict_len: bool = False
    train_size: float = 0.8
    tagging: bool = True
    max_samples: Optional[int] = None
    supervised: bool = True

@dataclass
class TrainingArgs:
    """Training configuration arguments."""
    # Training parameters
    epochs: int = 500
    batch_size: int = 32
    lr: float = 1e-4
    beta1: float = 0.9
    beta2: float = 0.999
    op_eps: float = 1e-8
    weight_decay: float = 0.01
    
    # Scheduling parameters
    warmup_steps: int = 500
    scheduler_type: str = "cosine"  # "cosine", "linear", or "none"
    min_lr_ratio: float = 0.1  # minimum lr as ratio of initial lr
    
    # Training options
    compile: bool = False
    gradient_clip: Optional[float] = None
    max_val_acc: Optional[float] = 0.99
    
    # Logging and misc
    log_level: str = "INFO"
    seed: Optional[int] = None  # Set dynamically if None
    project_name: str = "word_problem_trns"
    exp_name: Optional[str] = None  # Experiment name
    run_name: Optional[str] = None
    logging: bool = True