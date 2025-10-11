############################################################################
# Configuration for the model
############################################################################

from dataclasses import dataclass, field
from typing import Optional, Any, Dict, Union, Callable, Literal
import torch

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
    block_type: Literal["pre-norm", "post-norm", "sandwich"] = "sandwich"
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
