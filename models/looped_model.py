############################################################################
# Looped model architecture
############################################################################

import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from typing import Optional, Union, Callable

from .base_model import Block, get_norm_fn
from .configs import ModelArgs

class TimestepEmbedder(nn.Module):
    """Embeds scalar timesteps into vector representations."""
    def __init__(self, hidden_size, frequency_embedding_size=256):
        super().__init__()
        # FIX: Explicitly set the dtype for the linear layers.
        self.mlp = nn.Sequential(
            nn.Linear(frequency_embedding_size, hidden_size, bias=True, dtype=torch.bfloat16),
            nn.SiLU(),
            nn.Linear(hidden_size, hidden_size, bias=True, dtype=torch.bfloat16),
        )
        self.frequency_embedding_size = frequency_embedding_size

    def forward(self, t: torch.Tensor):
        t_freq = self.timestep_embedding(t, self.frequency_embedding_size)
        # Cast the float32 embedding to the MLP's bfloat16 dtype
        return self.mlp(t_freq.to(self.mlp[0].weight.dtype))

    @staticmethod
    def timestep_embedding(t: torch.Tensor, dim: int, max_period=10000):
        half = dim // 2
        freqs = torch.exp(-math.log(max_period) * torch.arange(start=0, end=half, dtype=torch.float32) / half).to(device=t.device)
        args = t.float().unsqueeze(1) * freqs
        embedding = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
        if dim % 2:
            embedding = torch.cat([embedding, torch.zeros_like(embedding[:, :1])], dim=-1)
        return embedding

class Adapter(nn.Module):
    def __init__(self, hidden_dim: int, injection_type: str = 'linear'):
        super().__init__()
        self.injection_type = injection_type
        if self.injection_type == 'linear':
            self.projection = nn.Linear(2 * hidden_dim, hidden_dim, bias=False, dtype=torch.bfloat16)
        elif self.injection_type != 'add':
            raise ValueError(f"Unknown injection type: {injection_type}")

    def forward(self, static_input: torch.Tensor, dynamic_input: torch.Tensor) -> torch.Tensor:
        if self.injection_type == 'linear':
            combined_input = torch.cat((static_input, dynamic_input), dim=-1)
            return self.projection(combined_input)
        elif self.injection_type == 'add':
            return static_input + dynamic_input

class LoopedBlock(nn.Module):
    def __init__(self,
                 layers_to_loop: nn.ModuleList,
                 config: ModelArgs,
                 sampler: Callable[[], tuple[int, int]],
                 timestep_embedder: Optional[nn.Module] = None):
        super().__init__()
        self.layers_to_loop = layers_to_loop
        self.adapter = Adapter(config.d_model, injection_type=config.injection_type)
        self.sampler = sampler
        self.config = config
        self.timestep_embedder = timestep_embedder

    def forward(self, hidden_states: torch.Tensor, num_iterations: Optional[int] = None) -> tuple[torch.Tensor, int]:
        static_input = hidden_states
        
        # 1. Initialize the dynamic (recurrent) state
        if self.config.state_init == 'static':
            dynamic_input = static_input.clone()
        elif self.config.state_init == 'zero':
            dynamic_input = torch.zeros_like(static_input)
        elif self.config.state_init == 'normal':
            dynamic_input = torch.randn_like(static_input)
        else:
            raise ValueError(f"Unknown state_init: {self.config.state_init}")
        
        # 2. Determine the number of iterations
        if num_iterations is not None:
            # If a specific number is passed, run them all with gradients
            num_steps_no_grad = 0
            num_steps_with_grad = num_iterations
        else:
            # Otherwise, use the sampler for TBPTT
            num_steps_no_grad, num_steps_with_grad = self.sampler()
        
        total_iterations = num_steps_no_grad + num_steps_with_grad
        
        # 3. Run the 'no_grad' loop (computationally cheap)
        with torch.no_grad():
            for step in range(num_steps_no_grad):
                dynamic_input = self._recurrent_step(static_input, dynamic_input, step)

        # 4. Run the 'grad' loop (for backpropagation)
        for step in range(num_steps_with_grad):
            current_step_idx = num_steps_no_grad + step
            dynamic_input = self._recurrent_step(static_input, dynamic_input, current_step_idx)
            
        return dynamic_input, total_iterations

    def _recurrent_step(self, static, dynamic, step_idx):
        # A. Inject static information into the dynamic state
        current_hidden_state = self.adapter(static, dynamic)

        # B. Inject timestep embedding if configured
        if self.timestep_embedder:
            step_tensor = torch.tensor([step_idx], device=current_hidden_state.device)
            time_emb = self.timestep_embedder(step_tensor)
            current_hidden_state = current_hidden_state + time_emb.unsqueeze(1) # Add to sequence dim

        # C. Inject noise if configured
        noise = self.config.intermediate_noise_injection
        if noise > 0 and self.training:
             current_hidden_state = current_hidden_state * (1 - noise) + torch.randn_like(current_hidden_state) * noise

        # D. Process through the recurrent layers
        for layer in self.layers_to_loop:
            current_hidden_state = layer(current_hidden_state)
            
        return current_hidden_state

class LoopedGPT(nn.Module):
    def __init__(self, config: ModelArgs):
        super().__init__()
        assert all(p is not None for p in [config.loop_start_layer, config.loop_end_layer])
        self.config = config
        
        # Word embedding
        self.embedding = nn.Embedding(config.vocab_size, config.d_model, dtype=torch.bfloat16)

        # Layers
        all_layers = nn.ModuleList([Block(config) for _ in range(config.n_layers)])
        start, end = config.loop_start_layer, config.loop_end_layer
        assert 0 <= start < end <= config.n_layers, "Invalid loop layer range"
        self.pre_loop_layers = nn.ModuleList(all_layers[:start])
        layers_to_loop = nn.ModuleList(all_layers[start:end])
        self.post_loop_layers = nn.ModuleList(all_layers[end:])

        # Timestep embedder (optional)
        timestep_embedder = TimestepEmbedder(config.d_model) if config.embed_step else None

        # Looped block with sampler
        self.looped_block = LoopedBlock(
            layers_to_loop=layers_to_loop,
            config=config,
            sampler=self._get_iteration_sampler(),
            timestep_embedder=timestep_embedder
        )
        
        # Final normalization and output head
        Norm = get_norm_fn(config.norm_class_name)
        self.final_norm = Norm(config.d_model, eps=config.norm_eps)
        self.lm_head = nn.Linear(config.d_model, config.vocab_size, bias=False)

    def _get_iteration_sampler(self) -> Callable[[], tuple[int, int]]:
        """Creates a function that samples n (no_grad) and k (with_grad) steps."""
        n_mean = self.config.mean_recurrence - self.config.mean_backprop_depth
        k_mean = self.config.mean_backprop_depth

        def sampler():
            if not self.training:
                # During inference, run a fixed number of steps without grad
                return self.config.mean_recurrence, 0
            
            scheme = self.config.sampling_scheme
            if scheme == "fixed":
                n, k = n_mean, k_mean
            elif scheme == "simple":
                n = torch.randint(low=0, high=2 * n_mean + 1, size=(1,)).item()
                k = torch.randint(low=1, high=2 * k_mean + 1, size=(1,)).item()
            elif scheme == "poisson-unbounded":
                n = torch.poisson(torch.tensor(float(n_mean))).int().item()
                k = torch.randint(low=1, high=2 * k_mean + 1, size=(1,)).item()
            else:
                raise ValueError(f"Unknown sampling scheme: {scheme}")
            
            return max(0, n), max(1, k)
        return sampler

    def forward(self, idx: torch.Tensor, targets: Optional[torch.Tensor] = None, num_iterations: Optional[int] = None):
        hidden_states = self.embedding(idx)
        
        for layer in self.pre_loop_layers:
            hidden_states = layer(hidden_states)
            
        hidden_states, total_iterations_run = self.looped_block(
            hidden_states, 
            num_iterations=num_iterations
        )
        
        for layer in self.post_loop_layers:
            hidden_states = layer(hidden_states)
            
        hidden_states = self.final_norm(hidden_states)
        logits = self.lm_head(hidden_states.float())
        
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1), ignore_index=-1)
            
        return logits, loss, total_iterations_run