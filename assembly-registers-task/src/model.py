import torch
import torch.multiprocessing as mp
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
import math
import random
import argparse
from typing import Dict, List, Optional, Tuple, Any
import time
import einops

import wandb
from dataclasses import dataclass, field


def norm(x: torch.Tensor) -> torch.Tensor:
    return F.rms_norm(x, x.shape[-1:], eps=1e-6).type_as(x)

class RoPE(nn.Module):
    def __init__(self, d_head: int, rope_base: float, max_len: int):
        super().__init__()
        assert d_head % 4 == 0, "d_head must be divisible by 4 for this specific RoPE implementation"
        self.d_head = d_head
        self.d_head_half = d_head // 2
        inv_freq_part1 = rope_base ** (-torch.arange(0, d_head // 4, dtype=torch.float32) / (d_head // 4))
        inv_freq_part2 = torch.zeros(d_head // 4, dtype=torch.float32)
        inv_freq = torch.cat((inv_freq_part1, inv_freq_part2), dim=0)
        t = torch.arange(max_len, dtype=torch.float32)
        freqs = torch.einsum('i, j -> i j', t, inv_freq)
        rope_cos = torch.cos(freqs)
        rope_sin = torch.sin(freqs)
        self.register_buffer('rope_cos', rope_cos.unsqueeze(0).unsqueeze(0), persistent=False)
        self.register_buffer('rope_sin', rope_sin.unsqueeze(0).unsqueeze(0), persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, n_heads, T_curr, d_head_val = x.size()
        assert d_head_val == self.d_head, "Head dimension mismatch in RoPE"
        x1 = x[..., :self.d_head_half]
        x2 = x[..., self.d_head_half:]
        cos = self.rope_cos[:, :, :T_curr, :]
        sin = self.rope_sin[:, :, :T_curr, :]
        y1 = cos * x1 - sin * x2
        y2 = sin * x1 + cos * x2
        return torch.cat((y1, y2), dim=-1).type_as(x)

@dataclass
class ModelArgs:
    vocab_size: int = -1
    d_model: int = 768
    n_heads: int = 12
    n_layers: int = 12
    max_len: int = 256
    rope_base: float = 1000.0 # or 10000.0
    dropout_rate: float = 0.0
    pad_token_id: int = -1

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
    

