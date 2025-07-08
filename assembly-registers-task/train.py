import torch
import torch.multiprocessing as mp
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, random_split, Dataset
import torch.nn.functional as F
import math
import random
import argparse
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple, Any
import time
import einops

from datagen import AssemblyDataset, AssemblySimulator, AssemblyTokenizer, PadCollate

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

@dataclass
class TrainingArgs:
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    batch_size: int = 64
    max_iters: int = 10000
    learning_rate: float = 3e-4
    weight_decay: float = 0.01
    beta1: float = 0.9
    beta2: float = 0.95
    grad_clip: float = 1.0
    decay_lr: bool = True
    warmup_iters: int = 1000
    lr_decay_iters: int = 15000
    min_lr: float = 3e-5
    log_interval: int = 50
    eval_interval: int = 500
    eval_iters: int = 100
    seed: int = 42
    train_split: float = 0.9
    save_path: str = "assembly_gpt_final.pth"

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

def get_lr(it: int, config: TrainingArgs) -> float:
    if it < config.warmup_iters:
        return config.learning_rate * it / config.warmup_iters
    if it > config.lr_decay_iters:
        return config.min_lr
    decay_ratio = (it - config.warmup_iters) / (config.lr_decay_iters - config.warmup_iters)
    assert 0 <= decay_ratio <= 1
    return config.min_lr + 0.5 * (1.0 + math.cos(math.pi * decay_ratio)) * (config.learning_rate - config.min_lr)

def create_loss_mask(input_ids: torch.Tensor, tokenizer: AssemblyTokenizer) -> torch.Tensor:
    targets = input_ids[:, 1:].clone()
    end_of_prog_token_id = tokenizer.token_to_id[']']
    
    for i in range(input_ids.shape[0]):
        prog_end_indices = (input_ids[i] == end_of_prog_token_id).nonzero(as_tuple=True)[0]
        if prog_end_indices.numel() > 0:
            last_bracket_idx = prog_end_indices[-1]
            targets[i, :last_bracket_idx + 1] = -1
        else:
            targets[i, :] = -1
            
    targets[input_ids[:, 1:] == tokenizer.pad_token_id] = -1
    return targets

@torch.no_grad()
def evaluate(model: GPT, loader: DataLoader, config: TrainingArgs, tokenizer: AssemblyTokenizer) -> float:
    model.eval()
    losses = []
    for _ in range(config.eval_iters):
        try:
            batch = next(iter(loader))
        except StopIteration:
            break
        batch = batch.to(config.device)
        labels = create_loss_mask(batch, tokenizer)
        _, loss = model(batch[:, :-1], labels)
        if loss is not None and torch.isfinite(loss):
            losses.append(loss.item())

    model.train()
    return sum(losses) / len(losses) if losses else float('inf')

def train(model_cfg: ModelArgs, data_cfg: Dict[str, Any], train_cfg: TrainingArgs):
    random.seed(train_cfg.seed)
    torch.manual_seed(train_cfg.seed)

    dataset = AssemblyDataset(**data_cfg)
    tokenizer = dataset.tokenizer
    model_cfg.vocab_size, model_cfg.pad_token_id = dataset.vocab_size, tokenizer.pad_token_id

    train_size = int(train_cfg.train_split * len(dataset))
    train_set, val_set = random_split(dataset, [train_size, len(dataset) - train_size])
    pad_collate = PadCollate(pad_id=tokenizer.pad_token_id)
    train_loader = DataLoader(train_set, batch_size=train_cfg.batch_size, shuffle=True, collate_fn=pad_collate)
    val_loader = DataLoader(val_set, batch_size=train_cfg.batch_size, shuffle=False, collate_fn=pad_collate)
    print(f"Data: {len(dataset)} samples. Train: {len(train_set)}, Val: {len(val_set)}. Vocab: {model_cfg.vocab_size}.")

    model = GPT(model_cfg).to(train_cfg.device)
    optimizer = optim.AdamW(model.parameters(), lr=train_cfg.learning_rate, weight_decay=train_cfg.weight_decay, betas=(train_cfg.beta1, train_cfg.beta2))
    print(f"Model: {sum(p.numel() for p in model.parameters() if p.requires_grad):,} params. Training on {train_cfg.device}.")

    iter_num, best_val_loss, data_iter = 0, float('inf'), iter(train_loader)
    start_time = time.time()
    
    while iter_num < train_cfg.max_iters:
        for pg in optimizer.param_groups:
            pg['lr'] = get_lr(iter_num, train_cfg)

        if iter_num > 0 and iter_num % train_cfg.eval_interval == 0:
            val_loss = evaluate(model, val_loader, train_cfg, tokenizer)
            print(f"Iter {iter_num:6d} | Val Loss: {val_loss:.4f} | LR: {optimizer.param_groups[0]['lr']:.2e}")
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                torch.save(model.state_dict(), train_cfg.save_path)
                print(f"  -> New best val loss. Model saved to {train_cfg.save_path}")

        try:
            batch = next(data_iter)
        except StopIteration:
            data_iter = iter(train_loader)
            batch = next(data_iter)

        batch = batch.to(train_cfg.device)
        labels = create_loss_mask(batch, tokenizer)
        
        optimizer.zero_grad(set_to_none=True)
        _, loss = model(batch[:, :-1], labels)
        
        if loss is not None and torch.isfinite(loss):
             loss.backward()
             if train_cfg.grad_clip > 0:
                 nn.utils.clip_grad_norm_(model.parameters(), train_cfg.grad_clip)
             optimizer.step()
        
        if iter_num % train_cfg.log_interval == 0:
            print(f"Iter {iter_num:6d} | Train Loss: {loss.item():.4f} | Elapsed: {time.time() - start_time:.2f}s")
            
        iter_num += 1

if __name__ == '__main__':

    try:
        mp.set_sharing_strategy('file_system')
    except RuntimeError:
        pass

    parser = argparse.ArgumentParser(description="Train a GPT model on a synthetic assembly language.")
    parser.add_argument('--config', type=str, default='quick_test', choices=['quick_test', 'arithmetic', 'loops'], help='Which configuration to run.')
    args = parser.parse_args()

    num_samples = 10 ** 6

    data_configs = {
        'quick_test': {"num_registers": 2, "modulus": 8, "max_program_len": 8, "max_exec_steps": 2, "num_samples": num_samples, "max_loops": 0, "max_nesting_depth": 0, "mode": "state_by_state", "include_initial_state": True, "enable_add_sub": True, "enable_cp": True, "enable_load": True, "enable_loops": False, "seed": 42},
        'arithmetic': {"num_registers": 2, "modulus": 16, "max_program_len": 8, "max_exec_steps": 10, "num_samples": num_samples, "max_loops": 0, "max_nesting_depth": 0, "mode": "direct_to_final", "include_initial_state": True, "enable_add_sub": True, "enable_cp": True, "enable_load": True, "enable_loops": False, "seed": 42},
        'loops': {"num_registers": 4, "modulus": 16, "max_program_len": 15, "max_exec_steps": 20, "num_samples": num_samples, "max_loops": 4, "max_nesting_depth": 2, "mode": "state_by_state", "include_initial_state": True, "enable_add_sub": True, "enable_cp": True, "enable_load": True, "enable_loops": True, "seed": 42},
    }

    d_model = 768
    n_heads = 12
    n_layers = 12
    batch_size = 256
    weight_decay = 0.1
    warmup_iters = 1000
    dropout = 0
    grad_clip = 1
    max_iters = 10000
    eval_interval = 100
    log_interval = 50
    learning_rate = 1e-3
    final_learning_rate = 1e-5
    max_len = 128
    
    training_configs = {
        # 'quick_test': TrainingArgs(batch_size=16, max_iters=500, eval_interval=100, log_interval=20, lr_decay_iters=500, warmup_iters=50),
        # 'arithmetic': TrainingArgs(batch_size=128, max_iters=8000, lr_decay_iters=8000, learning_rate=6e-4, min_lr=6e-5, warmup_iters=200, log_interval=20, eval_interval=250, save_path='arithmetic_gpt.pth'),
        # 'loops': TrainingArgs(batch_size=64, max_iters=15000, lr_decay_iters=15000, learning_rate=3e-4, min_lr=3e-5, warmup_iters=1000, log_interval=50, eval_interval=500, save_path='loops_gpt.pth'),

        # 'quick_test': TrainingArgs(batch_size=batch_size, max_iters=max_iters, lr_decay_iters=max_iters, learning_rate=learning_rate, min_lr=final_learning_rate, warmup_iters=warmup_iters, log_interval=log_interval, eval_interval=eval_interval),
        'quick_test': TrainingArgs(batch_size=batch_size, max_iters=max_iters, lr_decay_iters=max_iters, learning_rate=5e-4, min_lr=final_learning_rate, warmup_iters=warmup_iters, log_interval=log_interval, eval_interval=eval_interval),
        'arithmetic': TrainingArgs(batch_size=batch_size, max_iters=max_iters, lr_decay_iters=max_iters, learning_rate=learning_rate, min_lr=final_learning_rate, warmup_iters=warmup_iters, log_interval=log_interval, eval_interval=eval_interval, save_path='arithmetic_gpt.pth'),
        'loops': TrainingArgs(batch_size=batch_size, max_iters=max_iters, lr_decay_iters=max_iters, learning_rate=learning_rate, min_lr=final_learning_rate, warmup_iters=warmup_iters, log_interval=log_interval, eval_interval=eval_interval, save_path='loops_gpt.pth'),
    }
    
    model_configs = {
        # 'quick_test': ModelArgs(d_model=64, n_heads=4, n_layers=3, max_len=128),
        # 'arithmetic': ModelArgs(d_model=128, n_heads=4, n_layers=6, max_len=128, dropout_rate=0.0),
        # 'loops': ModelArgs(d_model=256, n_heads=8, n_layers=8, max_len=256, dropout_rate=0.0),
        'quick_test': ModelArgs(d_model=d_model, n_heads=n_heads, n_layers=n_layers, max_len=max_len),
        'arithmetic': ModelArgs(d_model=d_model, n_heads=n_heads, n_layers=n_layers, max_len=max_len),
        'loops': ModelArgs(d_model=d_model, n_heads=n_heads, n_layers=8, max_len=max_len),
    }

    print(f"Running with configuration: {args.config}")
    train(model_configs[args.config], data_configs[args.config], training_configs[args.config])
