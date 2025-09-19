############################################################################
# Configuration for the model
############################################################################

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
