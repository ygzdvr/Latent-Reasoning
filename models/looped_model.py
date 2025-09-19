############################################################################
# Looped model architecture
############################################################################

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Union, Callable

from .base_model import Block
from .utils import norm
from .configs import ModelArgs

class Adapter(nn.Module):
    def __init__(self, hidden_dim: int, init_identity: bool = False):
        super().__init__()
        self.projection = nn.Linear(2 * hidden_dim, hidden_dim, bias=False, dtype=torch.bfloat16)
        if init_identity:
            with torch.no_grad():
                self.projection.weight[:, :hidden_dim].zero_()
                self.projection.weight[:, hidden_dim:].copy_(torch.eye(hidden_dim))

    def forward(self, static_input: torch.Tensor, dynamic_input: torch.Tensor) -> torch.Tensor:
        combined_input = torch.cat((static_input, dynamic_input), dim=-1)
        return self.projection(combined_input)

class LoopedBlock(nn.Module):
    def __init__(self,
                 layers_to_loop: nn.ModuleList,
                 hidden_dim: int,
                 k: Union[int, Callable[[], int]],
                 init_identity: bool = False):
        super().__init__()
        self.layers_to_loop = layers_to_loop
        self.adapter = Adapter(hidden_dim, init_identity=init_identity)
        self.k = k

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        static_input = hidden_states
        dynamic_input = hidden_states
        num_iterations = self.k() if callable(self.k) else self.k
        if num_iterations == 0 or num_iterations == 1:
            for layer in self.layers_to_loop:
                hidden_states = layer(hidden_states)
        else:
            for _ in range(num_iterations):
                adapter_output = self.adapter(static_input, dynamic_input)
                current_hidden_state = adapter_output
                for layer in self.layers_to_loop:
                    current_hidden_state = layer(current_hidden_state)
                dynamic_input = current_hidden_state
        return hidden_states, num_iterations

class LoopedGPT(nn.Module):
    def __init__(self, config: ModelArgs):
        super().__init__()
        assert all(p is not None for p in [config.k, config.loop_start_layer, config.loop_end_layer])
        self.config = config
        self.embedding = nn.Embedding(config.vocab_size, config.d_model, dtype=torch.bfloat16)
        all_layers = nn.ModuleList([Block(config) for _ in range(config.n_layers)])
        self.lm_head = nn.Linear(config.d_model, config.vocab_size, bias=False)
        start, end = config.loop_start_layer, config.loop_end_layer
        assert 0 <= start < end <= config.n_layers, "Invalid loop layer range"
        self.pre_loop_layers = nn.ModuleList(all_layers[:start])
        layers_to_loop = nn.ModuleList(all_layers[start:end])
        self.post_loop_layers = nn.ModuleList(all_layers[end:])
        self.looped_block = LoopedBlock(
            layers_to_loop=layers_to_loop,
            hidden_dim=config.d_model,
            k=config.k,
            init_identity=config.adapter_init_identity
        )

    def forward(self, idx: torch.Tensor, targets: Optional[torch.Tensor] = None):
        hidden_states = self.embedding(idx)
        for layer in self.pre_loop_layers:
            hidden_states = layer(hidden_states)
        hidden_states, num_iterations = self.looped_block(hidden_states)
        for layer in self.post_loop_layers:
            hidden_states = layer(hidden_states)
        hidden_states = norm(hidden_states)
        logits = self.lm_head(hidden_states.float())
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1), ignore_index=-1)
        return logits, loss, num_iterations
