import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, random_split
import math
import random
import os
from typing import Dict, Any
import time

import wandb

# Import from the older datagen version
from src.datagen import AssemblyDataset, AssemblyTokenizer, PadCollate
# Import LoopedGPT instead of GPT
from src.looped import LoopedGPT2  # Assuming you save the LoopedGPT as looped_model.py
from src.exp_helpers import create_experiment_directory, save_experiment_config, launch_wandb_run, save_checkpoint
from src.configs import TrainingArgs, ModelArgs


def get_lr(it: int, config: TrainingArgs, n_layers: int) -> float:
    config_learning_rate = config.learning_rate / n_layers
    config_min_lr = config.min_lr / n_layers
    if it < config.warmup_iters:
        return config_learning_rate * it / config.warmup_iters
    if it > config.lr_decay_iters:
        return config_min_lr
    decay_ratio = (it - config.warmup_iters) / (config.lr_decay_iters - config.warmup_iters)
    assert 0 <= decay_ratio <= 1
    return config_min_lr + 0.5 * (1.0 + math.cos(math.pi * decay_ratio)) * (config_learning_rate - config_min_lr)


def create_loss_mask(input_ids: torch.Tensor, tokenizer: AssemblyTokenizer) -> torch.Tensor:
    targets = input_ids[:, 1:].clone()
    end_of_prog_token_id = tokenizer.token_to_id[']']
    
    for i in range(input_ids.shape[0]):
        prog_end_indices = (input_ids[i] == end_of_prog_token_id).nonzero(as_tuple=True)[0]
        if prog_end_indices.numel() > 0:
            last_bracket_idx = prog_end_indices[-1]
            targets[i, :last_bracket_idx] = -1
        else:
            targets[i, :] = -1
            
    targets[input_ids[:, 1:] == tokenizer.pad_token_id] = -1
    return targets


def get_optimal_loops(iter_num: int, max_iters: int, min_loops: int = 1, max_loops: int = 5) -> int:
    """Dynamic loop scheduling: start with fewer loops, increase as training progresses"""
    progress = iter_num / max_iters
    if progress < 0.3:
        return min_loops
    elif progress < 0.6:
        return min_loops + 1
    elif progress < 0.8:
        return min_loops + 2
    else:
        return max_loops


# Modified eval_wrapper for LoopedGPT
def eval_wrapper(model_cfg: ModelArgs, data_cfg: Dict[str, Any], train_cfg: TrainingArgs, path: str, n_loops: int = 3) -> dict: 
    # Create experiment directory
    exp_dir = create_experiment_directory(model_cfg, train_cfg)
    
    # Save experiment configurations
    save_experiment_config(exp_dir, model_cfg, data_cfg, train_cfg)
    
    # Launch WandB run if enabled
    wandb_run_name = launch_wandb_run(model_cfg, data_cfg, train_cfg, exp_dir)

    # Set seeds
    random.seed(train_cfg.seed)
    torch.manual_seed(train_cfg.seed)

    # Create dataset and tokenizer
    print("Creating Eval dataset...")
    val_set = AssemblyDataset(**data_cfg)
    tokenizer = val_set.tokenizer
    model_cfg.vocab_size, model_cfg.pad_token_id = val_set.vocab_size, tokenizer.pad_token_id
    pad_collate = PadCollate(pad_id=tokenizer.pad_token_id)
    val_loader = DataLoader(val_set, batch_size=train_cfg.batch_size, shuffle=False, collate_fn=pad_collate)
    
    print(f"Val: {len(val_set)}. Vocab: {model_cfg.vocab_size}.")

    # Initialize LoopedGPT model
    model = LoopedGPT2(
        vocab_size=model_cfg.vocab_size,
        d_model=getattr(model_cfg, 'd_model', 512),
        n_heads=getattr(model_cfg, 'n_heads', 8),
        n_layers=getattr(model_cfg, 'n_layers', 6),
        dropout=getattr(model_cfg, 'dropout', 0.1)
    ).to(train_cfg.device)
    
    # Load the checkpoint
    ckpt = torch.load(path, map_location=train_cfg.device)

    if isinstance(ckpt, dict):
        model.load_state_dict(ckpt["model_state_dict"], strict=True)
    else:
        model.load_state_dict(ckpt, strict=True)

    model.eval() 
    print(f"Loaded weights from {path}")
    metrics = evaluate(model, val_loader, train_cfg, tokenizer, n_loops)
    return metrics


@torch.no_grad()
def evaluate(model: LoopedGPT2, loader: DataLoader, config: TrainingArgs, tokenizer: AssemblyTokenizer, n_loops: int = 3) -> Dict[str, float]:
    model.eval()
    losses = []
    total_tokens = 0
    correct_tokens = 0
    total_samples = 0
    correct_samples = 0
    
    # Track performance across different loop counts for analysis
    loop_performances = {i: [] for i in range(1, n_loops + 1)}
    
    for eval_iter in range(config.eval_iters):
        try:
            batch = next(iter(loader))
        except StopIteration:
            break
        batch = batch.to(config.device)
        labels = create_loss_mask(batch, tokenizer)
        
        # Forward pass with specified number of loops
        logits = model(batch[:, :-1], n_loops=n_loops)
        
        # Calculate loss manually (since LoopedGPT returns logits, not loss)
        loss = nn.functional.cross_entropy(
            logits.view(-1, logits.size(-1)), 
            labels.view(-1), 
            ignore_index=-1
        )

        # Calculate token accuracy
        predictions = torch.argmax(logits, dim=-1)
        valid_mask = labels != -1
        if valid_mask.sum() > 0:
            correct_tokens += (predictions == labels)[valid_mask].sum().item()
            total_tokens += valid_mask.sum().item()

        # Calculate sequence accuracy
        batch_size = labels.size(0)
        all_correct = ((predictions == labels) | ~valid_mask).all(dim=1)
        seq_correct = all_correct.sum().item()

        total_samples += batch_size
        correct_samples += seq_correct
        losses.append(loss.item())
        
        # Analyze performance across different loop counts (every 10th evaluation)
        if eval_iter % 10 == 0:
            for test_loops in range(1, min(n_loops + 1, 6)):
                test_logits = model(batch[:, :-1], n_loops=test_loops)
                test_loss = nn.functional.cross_entropy(
                    test_logits.view(-1, test_logits.size(-1)), 
                    labels.view(-1), 
                    ignore_index=-1
                )
                if test_loops in loop_performances:
                    loop_performances[test_loops].append(test_loss.item())

    model.train()
    
    metrics = {
        'val_loss': sum(losses) / len(losses) if losses else float('inf'),
        'val_perplexity': math.exp(sum(losses) / len(losses)) if losses else float('inf'),
        'val_token_accuracy': correct_tokens / total_tokens if total_tokens > 0 else 0.0,
        'val_sequence_accuracy': correct_samples / total_samples if total_samples > 0 else 0.0,
        'n_loops_used': n_loops
    }
    
    # Add loop-specific performance metrics
    for loops, loop_losses in loop_performances.items():
        if loop_losses:
            metrics[f'val_loss_{loops}_loops'] = sum(loop_losses) / len(loop_losses)
    
    return metrics


def train(model_cfg: ModelArgs, data_cfg: Dict[str, Any], train_cfg: TrainingArgs, loop_cfg: Dict[str, Any] = None):
    """Enhanced training function for LoopedGPT with experiment management."""
    
    # Default loop configuration
    if loop_cfg is None:
        loop_cfg = {
            'n_loops': 3,
            'dynamic_loops': False,
            'min_loops': 1,
            'max_loops': 5,
            'loop_curriculum': False
        }
    
    # Create experiment directory
    exp_dir = create_experiment_directory(model_cfg, train_cfg)
    
    # Save experiment configurations (including loop config)
    save_experiment_config(exp_dir, model_cfg, data_cfg, train_cfg)
    
    # Launch WandB run if enabled
    wandb_run_name = launch_wandb_run(model_cfg, data_cfg, train_cfg, exp_dir)

    # Set seeds
    random.seed(train_cfg.seed)
    torch.manual_seed(train_cfg.seed)

    # Create dataset and tokenizer
    print("Creating dataset...")
    dataset = AssemblyDataset(**data_cfg)
    tokenizer = dataset.tokenizer
    model_cfg.vocab_size, model_cfg.pad_token_id = dataset.vocab_size, tokenizer.pad_token_id

    # Split dataset
    train_size = int(train_cfg.train_split * len(dataset))
    train_set, val_set = random_split(dataset, [train_size, len(dataset) - train_size])
    pad_collate = PadCollate(pad_id=tokenizer.pad_token_id)
    train_loader = DataLoader(train_set, batch_size=train_cfg.batch_size, shuffle=True, collate_fn=pad_collate)
    val_loader = DataLoader(val_set, batch_size=train_cfg.batch_size, shuffle=False, collate_fn=pad_collate)
    
    print(f"Data: {len(dataset)} samples. Train: {len(train_set)}, Val: {len(val_set)}. Vocab: {model_cfg.vocab_size}.")

    # Initialize LoopedGPT model
    model = LoopedGPT2(
        vocab_size=model_cfg.vocab_size,
        d_model=getattr(model_cfg, 'd_model', 512),
        n_heads=getattr(model_cfg, 'n_heads', 8),
        n_layers=getattr(model_cfg, 'n_layers', 6),
        dropout=getattr(model_cfg, 'dropout', 0.1)
    ).to(train_cfg.device)
    
    optimizer = optim.AdamW(
        model.parameters(), 
        lr=train_cfg.learning_rate / getattr(model_cfg, 'n_layers', 6), 
        weight_decay=train_cfg.weight_decay, 
        betas=(train_cfg.beta1, train_cfg.beta2)
    )
    
    model_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"LoopedGPT Model: {model_params:,} params. Training on {train_cfg.device}.")
    print(f"Loop Configuration: {loop_cfg}")
    
    # Log model architecture and loop config to WandB
    if train_cfg.use_wandb and wandb_run_name:
        wandb.log({
            "model_parameters": model_params,
            "model_type": "LoopedGPT2",
            **{f"loop_{k}": v for k, v in loop_cfg.items()}
        })

    # Training loop setup
    iter_num = 0
    best_val_loss = float('inf')
    data_iter = iter(train_loader)
    start_time = time.time()
    
    # Training metrics tracking
    train_losses = []
    train_accuracies = []
    loop_usage_stats = {i: 0 for i in range(1, loop_cfg['max_loops'] + 1)}
    
    print("Starting LoopedGPT training...")
    print(f"Experiment directory: {exp_dir}")
    
    while iter_num < train_cfg.max_iters:
        # Determine number of loops for this iteration
        if loop_cfg['dynamic_loops']:
            current_loops = get_optimal_loops(iter_num, train_cfg.max_iters, 
                                            loop_cfg['min_loops'], loop_cfg['max_loops'])
        elif loop_cfg['loop_curriculum']:
            # Curriculum: start with fewer loops, gradually increase
            progress = iter_num / train_cfg.max_iters
            current_loops = loop_cfg['min_loops'] + int(progress * (loop_cfg['max_loops'] - loop_cfg['min_loops']))
        else:
            current_loops = loop_cfg['n_loops']
        
        loop_usage_stats[current_loops] += 1
        
        # Update learning rate
        current_lr = get_lr(iter_num, train_cfg, getattr(model_cfg, 'n_layers', 6))
        for pg in optimizer.param_groups:
            pg['lr'] = current_lr

        # Evaluation
        if iter_num > 0 and iter_num % train_cfg.eval_interval == 0:
            print(f"\nEvaluating at iteration {iter_num}...")
            val_metrics = evaluate(model, val_loader, train_cfg, tokenizer, current_loops)
            
            # Console logging
            print(f"Iter {iter_num:6d} | Val Loss: {val_metrics['val_loss']:.4f} | "
                  f"Val PPL: {val_metrics['val_perplexity']:.2f} | "
                  f"Val token Acc: {val_metrics['val_token_accuracy']:.3f} | "
                  f"Val sequence Acc: {val_metrics['val_sequence_accuracy']:.3f} | "
                  f"Loops: {current_loops} | LR: {current_lr:.2e}")
            
            # WandB logging
            if train_cfg.use_wandb and wandb_run_name:
                log_dict = {
                    "iteration": iter_num,
                    "learning_rate": current_lr,
                    "current_loops": current_loops,
                    **val_metrics
                }
                
                # Add training metrics averages if available
                if train_losses:
                    log_dict.update({
                        "train_loss": sum(train_losses) / len(train_losses),
                        "train_accuracy": sum(train_accuracies) / len(train_accuracies) if train_accuracies else 0.0
                    })
                    train_losses.clear()
                    train_accuracies.clear()
                
                # Add loop usage statistics
                total_usage = sum(loop_usage_stats.values())
                for loops, count in loop_usage_stats.items():
                    log_dict[f"loop_{loops}_usage_pct"] = (count / total_usage * 100) if total_usage > 0 else 0
                
                wandb.log(log_dict)
            
            # Save checkpoint and check if best
            is_best = val_metrics['val_loss'] < best_val_loss
            if is_best:
                best_val_loss = val_metrics['val_loss']
                print(f"  -> New best val loss: {best_val_loss:.4f}")
                
                if train_cfg.use_wandb and wandb_run_name:
                    wandb.log({"best_val_loss": best_val_loss})
            
            # Save checkpoint
            save_checkpoint(model, optimizer, model_cfg, iter_num, val_metrics, 
                          exp_dir, is_best, train_cfg)

        # Get next batch
        try:
            batch = next(data_iter)
        except StopIteration:
            data_iter = iter(train_loader)
            batch = next(data_iter)

        batch = batch.to(train_cfg.device)
        labels = create_loss_mask(batch, tokenizer)
        
        # Forward pass with LoopedGPT
        optimizer.zero_grad(set_to_none=True)
        logits = model(batch[:, :-1], n_loops=current_loops)
        
        # Calculate loss manually
        loss = nn.functional.cross_entropy(
            logits.view(-1, logits.size(-1)), 
            labels.view(-1), 
            ignore_index=-1
        )
        
        # Calculate training accuracy
        train_accuracy = 0.0
        if loss is not None and torch.isfinite(loss):
            with torch.no_grad():
                predictions = torch.argmax(logits, dim=-1)
                valid_mask = labels != -1
                if valid_mask.sum() > 0:
                    train_accuracy = (predictions == labels)[valid_mask].float().mean().item()
            
            # Backward pass
            loss.backward()
            if train_cfg.grad_clip > 0:
                grad_norm = nn.utils.clip_grad_norm_(model.parameters(), train_cfg.grad_clip)
            else:
                grad_norm = 0.0
            optimizer.step()
            
            # Store metrics for averaging
            train_losses.append(loss.item())
            train_accuracies.append(train_accuracy)
        else:
            grad_norm = 0.0
        
        # Console logging
        if iter_num % train_cfg.log_interval == 0:
            elapsed_time = time.time() - start_time
            effective_depth = current_loops * getattr(model_cfg, 'n_layers', 6)
            print(f"Iter {iter_num:6d} | Train Loss: {loss.item():.4f} | "
                  f"Train Acc: {train_accuracy:.3f} | "
                  f"Loops: {current_loops} (depth: {effective_depth}) | "
                  f"LR: {current_lr:.2e} | "
                  f"Elapsed: {elapsed_time:.2f}s")
            
            # Real-time WandB logging for training metrics
            if train_cfg.use_wandb and wandb_run_name:
                wandb.log({
                    "iteration": iter_num,
                    "train_loss_step": loss.item(),
                    "train_accuracy_step": train_accuracy,
                    "learning_rate": current_lr,
                    "current_loops": current_loops,
                    "effective_depth": effective_depth,
                    "grad_norm": grad_norm,
                    "elapsed_time": elapsed_time
                })
        
        # Save regular checkpoint
        if iter_num > 0 and iter_num % train_cfg.save_every == 0:
            save_checkpoint(model, optimizer, model_cfg, iter_num, 
                          {'train_loss': loss.item(), 'train_accuracy': train_accuracy}, 
                          exp_dir, False, train_cfg)
            
        iter_num += 1

    # Final evaluation with multiple loop counts
    print("\nFinal comprehensive evaluation...")
    final_metrics = {}
    for test_loops in range(1, min(6, loop_cfg['max_loops'] + 1)):
        loop_metrics = evaluate(model, val_loader, train_cfg, tokenizer, test_loops)
        final_metrics[f"final_{test_loops}_loops"] = loop_metrics
        print(f"Final {test_loops} loops - Val Loss: {loop_metrics['val_loss']:.4f} | "
              f"Val token Acc: {loop_metrics['val_token_accuracy']:.3f}")

    # Use the configured loop count for the main final metrics
    final_val_metrics = evaluate(model, val_loader, train_cfg, tokenizer, loop_cfg['n_loops'])
    
    # Save final checkpoint
    save_checkpoint(model, optimizer, model_cfg, iter_num, final_val_metrics, 
                   exp_dir, False, train_cfg)

    if train_cfg.use_wandb and wandb_run_name:
        # Log final metrics for all loop counts
        final_log = {}
        for loop_count, metrics in final_metrics.items():
            for k, v in metrics.items():
                final_log[f"{loop_count}_{k}"] = v
        
        final_log["training_completed"] = True
        
        # Add loop usage statistics
        total_usage = sum(loop_usage_stats.values())
        for loops, count in loop_usage_stats.items():
            final_log[f"final_loop_{loops}_usage_pct"] = (count / total_usage * 100) if total_usage > 0 else 0
        
        wandb.log(final_log)
        
        # Save model artifact
        artifact = wandb.Artifact(f"looped-model-{wandb.run.id}", type="model")
        artifact.add_file(os.path.join(exp_dir, "checkpoints", "best_model.pth"))
        wandb.log_artifact(artifact)
        
        wandb.finish()
    
    print(f"LoopedGPT training completed. Experiment saved to: {exp_dir}")
    print(f"Loop usage statistics: {loop_usage_stats}")
    return model, final_val_metrics, exp_dir