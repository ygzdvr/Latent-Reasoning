# src/recurrent_model.py

import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from dataclasses import dataclass
from typing import Optional, Tuple, Union
from src.configs import ModelArgs

@dataclass 
class RecurrentModelArgs(ModelArgs):
    """Extended config for recurrent model"""
    # Recurrent architecture
    n_layers_prelude: int = 2
    n_layers_recurrent: int = 4  
    n_layers_coda: int = 2
    
    # Recurrence settings
    mean_recurrence: int = 16
    mean_backprop_depth: int = 8
    max_recurrence: int = 64
    
    # Injection and initialization
    injection_type: str = "linear"  # "linear", "add", "gate", "ffn"
    state_init: str = "normal"  # "normal", "zero", "embed", "unit"
    sampling_scheme: str = "simple" 
    
    # Regularization
    intermediate_noise_injection: float = 0.0
    
    # Advanced features
    embed_step: bool = False
    randomize_embed_step: bool = False
    tie_embeddings: bool = True
    use_fused_head: str = "none"  # "none", "cce", "hhe"


def precompute_freqs_cis(dim: int, end: int, theta: float = 10000.0, condense_ratio: int = 1):
    """Precompute RoPE frequencies as in the paper"""
    with torch.autocast("cuda", enabled=False):
        inv_freqs = 1.0 / (theta ** (torch.arange(0, dim, 2, dtype=torch.float32) / dim))
        t = torch.arange(end, dtype=torch.float32) / condense_ratio
        freqs = torch.outer(t, inv_freqs).float()
        return torch.stack([torch.cos(freqs)[None, :, None, :], torch.sin(freqs)[None, :, None, :]], dim=4)


def apply_rotary_emb_complex_like(q: torch.Tensor, k: torch.Tensor, freqs_cis: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Apply RoPE as in the paper"""
    with torch.autocast("cuda", enabled=False):
        qk_r2 = torch.cat([q, k], dim=2).unflatten(dim=-1, sizes=(-1, 2)).float()
        rotated_qk_r2 = torch.stack([
            qk_r2[..., 0] * freqs_cis[..., 0] - qk_r2[..., 1] * freqs_cis[..., 1],
            qk_r2[..., 1] * freqs_cis[..., 0] + qk_r2[..., 0] * freqs_cis[..., 1],
        ], -1).flatten(3)
        return torch.split(rotated_qk_r2.type_as(q), q.shape[2], dim=2)


def norm(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """RMS Norm as used in the paper"""
    return F.rms_norm(x, x.shape[-1:], eps=eps).type_as(x)


class CausalSelfAttention(nn.Module):
    def __init__(self, config: RecurrentModelArgs, layer_id: int = 0):
        super().__init__()
        self.config = config
        self.n_head = config.n_heads
        self.n_kv_heads = config.n_heads  # Can be reduced for GQA
        self.head_dim = config.d_model // config.n_heads
        self.n_rep = self.n_head // self.n_kv_heads
        
        # QKV projection
        shape = (self.n_head + 2 * self.n_kv_heads) * self.head_dim
        self.chunks = [config.d_model, self.n_kv_heads * self.head_dim, self.n_kv_heads * self.head_dim]
        self.Wqkv = nn.Linear(config.d_model, shape, bias=False)
        
        # Output projection
        self.proj = nn.Linear(config.d_model, config.d_model, bias=False)
        self.layer_id = layer_id

    @staticmethod
    def repeat_kv(x: torch.Tensor, n_rep: int) -> torch.Tensor:
        """Repeat k/v heads for grouped query attention"""
        bs, slen, n_kv_heads, head_dim = x.shape
        if n_rep == 1:
            return x
        return (
            torch.unsqueeze(x, dim=3)
            .expand(bs, slen, n_kv_heads, n_rep, head_dim)
            .reshape(bs, slen, n_kv_heads * n_rep, head_dim)
        )

    def forward(self, x: torch.Tensor, freqs_cis: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        B, S, E = x.shape
        
        qkv = self.Wqkv(x)
        q, k, v = qkv.split(self.chunks, dim=2)
        
        # Reshape for attention
        q = q.view(B, S, self.n_head, self.head_dim)
        k = k.view(B, S, self.n_kv_heads, self.head_dim)
        
        # Apply rotary embeddings
        q, k = apply_rotary_emb_complex_like(q, k, freqs_cis=freqs_cis)
        
        # Repeat k/v heads if needed
        k = self.repeat_kv(k, self.n_rep)
        v = self.repeat_kv(v.view(B, S, self.n_kv_heads, self.head_dim), self.n_rep)
        
        # Scaled dot-product attention with causal mask
        y = F.scaled_dot_product_attention(
            q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), 
            is_causal=True, dropout_p=self.config.dropout_rate if self.training else 0.0
        )
        
        y = y.transpose(1, 2).reshape(B, S, E).contiguous()
        return self.proj(y)


class MLP(nn.Module):
    def __init__(self, config: RecurrentModelArgs, layer_id: int = 0, in_features: int = 0):
        super().__init__()
        in_features = config.d_model if in_features == 0 else in_features
        intermediate_size = config.d_model * 4  # Standard 4x expansion
        
        # Gated MLP (SwiGLU-style)
        self.gate_proj = nn.Linear(in_features, intermediate_size, bias=False)
        self.up_proj = nn.Linear(in_features, intermediate_size, bias=False)
        self.down_proj = nn.Linear(intermediate_size, config.d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class SandwichTransformerBlock(nn.Module):
    """Sandwich normalization block as described in the paper"""
    expanded = False

    def __init__(self, config: RecurrentModelArgs, layer_id: int):
        super().__init__()
        self.config = config
        self.layer_id = layer_id
        
        # Attention sublayer with sandwich norm
        self.norm_1 = nn.RMSNorm(config.d_model, eps=1e-6)
        self.attn = CausalSelfAttention(config, layer_id=layer_id)
        self.norm_2 = nn.RMSNorm(config.d_model, eps=1e-6)
        
        # MLP sublayer with sandwich norm
        self.norm_3 = nn.RMSNorm(config.d_model, eps=1e-6)
        self.mlp = MLP(config, layer_id=layer_id)
        self.norm_4 = nn.RMSNorm(config.d_model, eps=1e-6)

    def forward(self, x: torch.Tensor, freqs_cis: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        # Sandwich attention: norm(x + attn(norm(x)))
        x_hat = self.norm_2(x + self.attn(self.norm_1(x), freqs_cis, mask))
        
        # Sandwich MLP: norm(x + mlp(norm(x)))
        x = self.norm_4(x_hat + self.mlp(self.norm_3(x_hat)))
        
        return x


class RecurrentGPT(nn.Module):
    def __init__(self, config: RecurrentModelArgs, objective: dict = None):
        super().__init__()
        self.config = config
        
        # Token embeddings
        self.transformer = nn.ModuleDict({
            'wte': nn.Embedding(config.vocab_size, config.d_model),
            
            # Prelude layers
            'prelude': nn.ModuleList([
                SandwichTransformerBlock(config, i) 
                for i in range(config.n_layers_prelude)
            ]),
            
            # Input injection adapter
            'adapter': self._create_adapter(),
            
            # Core recurrent block
            'core_block': nn.ModuleList([
                SandwichTransformerBlock(config, i + config.n_layers_prelude)
                for i in range(config.n_layers_recurrent)
            ]),
            
            # Coda layers
            'coda': nn.ModuleList([
                SandwichTransformerBlock(config, 
                    i + config.n_layers_prelude + config.n_layers_recurrent)
                for i in range(config.n_layers_coda)
            ]),
            
            # Final norm
            'ln_f': nn.RMSNorm(config.d_model, eps=1e-6)
        })
        
        # Output head
        if config.tie_embeddings:
            self.lm_head = nn.Linear(config.d_model, config.vocab_size, bias=False)
            self.lm_head.weight = self.transformer.wte.weight
        else:
            self.lm_head = nn.Linear(config.d_model, config.vocab_size, bias=False)
        
        # Precompute RoPE frequencies
        head_dim = config.d_model // config.n_heads
        self.register_buffer("freqs_cis", precompute_freqs_cis(
            head_dim, config.max_len, theta=config.rope_base
        ), persistent=True)
        
        # Training state
        self.step = 0
        self.emb_scale = 1.0  # Can be configured
        
        # Initialize weights
        self.apply(self._init_weights)

    def _create_adapter(self):
        """Create input injection adapter"""
        if self.config.injection_type == "linear":
            return nn.Linear(self.config.d_model * 2, self.config.d_model, bias=False)
        elif self.config.injection_type == "ffn":
            return MLP(self.config, in_features=self.config.d_model * 2)
        else:
            return nn.Identity()

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def randomized_iteration_sampler(self) -> Tuple[torch.Tensor, torch.Tensor]:
        """Sample recurrence steps as in the paper"""
        if not self.training:
            return torch.tensor(self.config.mean_recurrence), torch.tensor(0)
        
        # Simple sampling scheme
        t = max(self.config.mean_recurrence - self.config.mean_backprop_depth, 0)
        s = self.config.mean_backprop_depth
        
        n = torch.randint(low=0, high=2 * t + 1, size=(1,))
        k = torch.randint(low=1, high=2 * s + 1, size=(1,))
        
        return n.to(dtype=torch.long), k.to(dtype=torch.long)

    def initialize_state(self, input_embeds: torch.Tensor) -> torch.Tensor:
        """Initialize recurrent state"""
        if self.config.state_init == "zero":
            return torch.zeros_like(input_embeds)
        elif self.config.state_init == "embed":
            return torch.randn_like(input_embeds) * (1.0 / math.sqrt(input_embeds.shape[-1]))
        elif self.config.state_init == "unit":
            x = torch.randn_like(input_embeds)
            std, mean = torch.std_mean(x, dim=-1, keepdim=True)
            return (x - mean) / (std + 1e-8)
        else:  # "normal"
            return torch.randn_like(input_embeds) * 0.02

    def core_block_forward(self, x: torch.Tensor, input_embeds: torch.Tensor, 
                          freqs_cis: torch.Tensor, mask: Optional[torch.Tensor], 
                          step: Union[torch.Tensor, int]) -> torch.Tensor:
        """Single recurrent step"""
        
        # Input injection
        if self.config.injection_type == "add":
            x = x + input_embeds
        elif self.config.injection_type == "gate":
            x = x * input_embeds
        elif self.config.injection_type in ["linear", "ffn"]:
            x = self.transformer.adapter(torch.cat([x, input_embeds], dim=-1))
        
        # Apply noise injection if configured
        if self.config.intermediate_noise_injection > 0:
            n = self.config.intermediate_noise_injection
            x = x * (1 - n) + torch.randn_like(x) * n
        
        # Apply core blocks
        for block in self.transformer.core_block:
            x = block(x, freqs_cis, mask)
        
        return x

    def iterate_forward(self, input_embeds: torch.Tensor, freqs_cis: torch.Tensor, 
                       mask: Optional[torch.Tensor], num_steps_pair: Optional[torch.Tensor] = None):
        """Main recurrent iteration logic"""
        
        # Initialize state
        x = self.initialize_state(input_embeds)
        
        # Sample iteration counts
        if num_steps_pair is None:
            num_steps_no_grad, num_steps_with_grad = self.randomized_iteration_sampler()
        else:
            if len(num_steps_pair) > 1:
                num_steps_no_grad, num_steps_with_grad = num_steps_pair
            else:
                num_steps_no_grad, num_steps_with_grad = num_steps_pair, torch.tensor(0)
        
        # Steps without gradients (for efficiency)
        with torch.no_grad():
            for step in range(num_steps_no_grad.item()):
                xk = x
                x = self.core_block_forward(xk, input_embeds, freqs_cis, mask, step)
        
        # Steps with gradients (truncated BPTT)
        for step in range(num_steps_with_grad.item()):
            xk = x
            x = self.core_block_forward(xk, input_embeds, freqs_cis, mask, 
                                      num_steps_no_grad.item() + step)
        
        return x, num_steps_no_grad, num_steps_with_grad, xk.detach()

    def forward(self, input_ids: torch.Tensor, targets: Optional[torch.Tensor] = None,
                attention_mask: Optional[torch.Tensor] = None, 
                position_ids: Optional[torch.Tensor] = None,
                num_steps_pair: Optional[torch.Tensor] = None,
                return_logits: bool = False) -> dict:
        
        B, T = input_ids.shape
        device = input_ids.device
        
        # Get RoPE frequencies
        if position_ids is None:
            freqs_cis = self.freqs_cis[:, :T].to(device)
        else:
            freqs_cis = self.freqs_cis.index_select(1, position_ids)
        
        # Token embeddings
        input_embeds = self.transformer.wte(input_ids)
        if self.emb_scale != 1:
            input_embeds = input_embeds * self.emb_scale
        
        # Prelude: embed into latent space
        for block in self.transformer.prelude:
            input_embeds = block(input_embeds, freqs_cis, attention_mask)
        
        # Recurrent iterations
        x, num_steps_no_grad, num_steps_with_grad, xk = self.iterate_forward(
            input_embeds, freqs_cis, attention_mask, num_steps_pair
        )
        
        # Coda: decode from latent space
        for block in self.transformer.coda:
            x = block(x, freqs_cis, attention_mask)
        
        x = self.transformer.ln_f(x)
        logits = self.lm_head(x)
        
        # Compute loss
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1), ignore_index=-1)
        
        return logits, loss

    @torch.no_grad()
    def generate(self, input_ids: torch.Tensor, max_new_tokens: int = 100,
                 num_recurrence_steps: int = None, temperature: float = 1.0,
                 top_k: Optional[int] = None) -> torch.Tensor:
        """Generate with recurrent model"""
        
        if num_recurrence_steps is None:
            num_recurrence_steps = self.config.mean_recurrence
        
        self.eval()
        
        for _ in range(max_new_tokens):
            # Crop context if too long
            idx_cond = input_ids if input_ids.size(1) <= self.config.max_len else input_ids[:, -self.config.max_len:]
            
            # Forward pass with fixed recurrence steps
            logits, _ = self.forward(idx_cond, num_steps_pair=torch.tensor([0, num_recurrence_steps]))
            
            # Get last token logits and apply temperature
            logits = logits[:, -1, :] / temperature
            
            # Apply top-k filtering
            if top_k is not None:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[:, [-1]]] = -float('inf')
            
            # Sample next token
            probs = F.softmax(logits, dim=-1)
            next_token = torch.multinomial(probs, num_samples=1)
            
            # Append to sequence
            input_ids = torch.cat([input_ids, next_token], dim=1)
            
            # Stop if we hit max sequence length
            if input_ids.size(1) >= self.config.max_len:
                break
        
        return input_ids


def create_recurrent_gpt_from_config(model_config: ModelArgs, **recurrent_kwargs) -> RecurrentGPT:
    """Convert ModelArgs to RecurrentModelArgs and create model"""
    
    # Convert to recurrent config
    recurrent_config = RecurrentModelArgs(
        # Copy base model config
        vocab_size=model_config.vocab_size,
        d_model=model_config.d_model,
        n_heads=model_config.n_heads,
        n_layers=model_config.n_layers,  # This becomes total effective layers
        max_len=model_config.max_len,
        dropout_rate=model_config.dropout_rate,
        rope_base=model_config.rope_base,
        pad_token_id=model_config.pad_token_id,
        
        # Set recurrent-specific defaults  
        n_layers_prelude=2,
        n_layers_recurrent=4,
        n_layers_coda=2,
        mean_recurrence=16,
        mean_backprop_depth=8,
        
        # Override with any provided kwargs
        **recurrent_kwargs
    )
    
    return RecurrentGPT(recurrent_config)