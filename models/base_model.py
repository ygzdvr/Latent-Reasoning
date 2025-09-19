############################################################################
# Base model architecture
############################################################################

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional
import einops

from .configs import ModelArgs
from .utils import norm

class RoPE(nn.Module):
    def __init__(self, d_head: int, rope_base: float, max_len: int):
        super().__init__()
        assert d_head % 2 == 0, "d_head must be divisible by 2 for RoPE"
        self.d_head = d_head
        
        # Create frequencies for half the dimensions
        inv_freq = 1.0 / (rope_base ** (torch.arange(0, d_head, 2, dtype=torch.float32) / d_head))
        
        t = torch.arange(max_len, dtype=torch.float32)
        freqs = torch.einsum('i,j->ij', t, inv_freq)  # [max_len, d_head//2]
        
        # Precompute cos and sin
        self.register_buffer('cos', freqs.cos().unsqueeze(0).unsqueeze(0), persistent=False)
        self.register_buffer('sin', freqs.sin().unsqueeze(0).unsqueeze(0), persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, n_heads, T, d = x.shape
        
        # Split into two halves for rotation
        x1 = x[..., :d//2]
        x2 = x[..., d//2:]
        
        # Get cos and sin for current sequence length
        cos = self.cos[:, :, :T, :]
        sin = self.sin[:, :, :T, :]
        
        # Apply rotation: (x1 + ix2) * (cos + i*sin)
        # Real part: x1*cos - x2*sin
        # Imaginary part: x1*sin + x2*cos
        y1 = x1 * cos - x2 * sin
        y2 = x1 * sin + x2 * cos
        
        # Concatenate back
        return torch.cat([y1, y2], dim=-1).type_as(x)


class Attention(nn.Module):
    def __init__(self, config: ModelArgs):
        super().__init__()
        assert config.d_model % config.n_heads == 0, "d_model must be divisible by n_heads"
        self.n_heads, self.head_dim = config.n_heads, config.d_model // config.n_heads
        self.qkv_proj = nn.Linear(config.d_model, 3 * config.d_model, bias=False, dtype=torch.bfloat16)
        self.out_proj = nn.Linear(config.d_model, config.d_model, bias=False, dtype=torch.bfloat16)
        self.rope = RoPE(self.head_dim, config.rope_base, config.max_len)
        self.dropout = config.dropout_rate

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, C = x.shape
        q, k, v = einops.rearrange(self.qkv_proj(x), 'b t (three head dim) -> three b head t dim', three=3, head=self.n_heads, dim=self.head_dim)
        q, k = self.rope(q), self.rope(k)
        y = F.scaled_dot_product_attention(q, k, v, dropout_p=self.dropout if self.training else 0.0, is_causal=True)
        return self.out_proj(y.transpose(1, 2).contiguous().view(B, T, C))

class Block(nn.Module):
    def __init__(self, config: ModelArgs):
        super().__init__()
        self.attn = Attention(config)
        self.linear1 = nn.Linear(config.d_model, 4 * config.d_model, bias=False, dtype=torch.bfloat16)
        self.linear2 = nn.Linear(4 * config.d_model, config.d_model, bias=False, dtype=torch.bfloat16)
        self.dropout = nn.Dropout(config.dropout_rate)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(norm(x))
        ffn_output = self.linear2(torch.square(F.relu(self.linear1(norm(x)))))
        x = x + self.dropout(ffn_output)
        return x



class GPT(nn.Module):
    def __init__(self, config: ModelArgs):
        super().__init__()
        self.config = config
        self.embedding = nn.Embedding(config.vocab_size, config.d_model, dtype=torch.bfloat16)
        self.transformer_blocks = nn.ModuleList([Block(config) for _ in range(config.n_layers)])
        self.lm_head = nn.Linear(config.d_model, config.vocab_size, bias=False)

    def forward(self, idx: torch.Tensor, targets: Optional[torch.Tensor] = None):
        x = self.embedding(idx)
        for block in self.transformer_blocks:
            x = block(x)
        x = norm(x)
        logits = self.lm_head(x.float())
        loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1), ignore_index=-1) if targets is not None else None
        return logits, loss
    

