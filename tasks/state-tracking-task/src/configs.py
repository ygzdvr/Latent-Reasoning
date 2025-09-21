from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional, Union, Callable
import os

# Use relative path for task data directory
TASK_ROOT = Path(__file__).parent.parent

@dataclass
class ModelArgs:
    """Model configuration arguments."""
    # Model type
    model_type: str = "LoopedGPT"
    # Basic model parameters
    d_model: int = 512
    n_heads: int = 8
    n_layers: int = 18
    dropout_rate: float = 0.0
    rope_base: float = 10000.0
    max_len: int = 2048
    vocab_size: int = -1  # Set dynamically from dataset
    
    # Looped model specific parameters
    n_recurrences: int = 1  # Number of loops/recurrences through the model
    loop_start_layer: Optional[int] = 3
    loop_end_layer: Optional[int] = 9
    k: Optional[Union[int, Callable[[], int]]] = None
    adapter_init_identity: bool = False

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