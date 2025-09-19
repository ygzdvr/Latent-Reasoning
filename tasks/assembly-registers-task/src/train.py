############################################################################
# Training loop for the assembly language
############################################################################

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


# NOTE: this is a fix for issues with the parallel datagen on some systems (if you run into issues related to file descriptors, uncomment the following two lines) - default sharing strategy is file_descriptor, file_system fixes that
# import torch.multiprocessing
# torch.multiprocessing.set_sharing_strategy('file_system')


# Import from the older datagen version
from src.datagen import AssemblyDataset, AssemblyTokenizer, PadCollate
from src.configs import TrainingArgs, DatasetArgs

from dataclasses import asdict

# Add root directory to sys.path for absolute imports
import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), '..', '..', '..'))

# Import models from absolute path
from models.looped_model import LoopedGPT
from models.base_model import GPT
from models.configs import ModelArgs

# Import utils from local module
from src.utils import create_experiment_directory, save_experiment_config, launch_wandb_run, save_checkpoint


def get_lr(it: int, config: TrainingArgs) -> float:
    """
    Learning rate scheduler with explicit mode control.
    
    Args:
        it: Current iteration
        config: TrainingArgs 
        lr_mode: One of ["constant", "warmup", "decay", "warmup_decay"]
    """
    base_lr = config.learning_rate
    min_lr = config.min_lr
    lr_mode = config.lr_mode

    if lr_mode == "constant":
        return base_lr
    
    elif lr_mode == "warmup":
        if it < config.warmup_iters:
            return base_lr * it / config.warmup_iters
        return base_lr
    
    elif lr_mode == "decay":
        if it > config.lr_decay_iters:
            return min_lr
        decay_ratio = it / config.lr_decay_iters
        return min_lr + 0.5 * (1.0 + math.cos(math.pi * decay_ratio)) * (base_lr - min_lr)
    
    elif lr_mode == "warmup_decay":
        # Warmup phase
        if it < config.warmup_iters:
            return base_lr * it / config.warmup_iters
        # Decay phase
        if it > config.lr_decay_iters:
            return min_lr
        # Cosine decay between warmup and decay
        decay_ratio = (it - config.warmup_iters) / (config.lr_decay_iters - config.warmup_iters)
        assert 0 <= decay_ratio <= 1
        return min_lr + 0.5 * (1.0 + math.cos(math.pi * decay_ratio)) * (base_lr - min_lr)
    
    else:
        raise ValueError(f"Unknown lr_mode: {lr_mode}. Use 'constant', 'warmup', 'decay', or 'warmup_decay'")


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

# this is meant to be a wrapper for the evaluate function below
# it loads in a previously saved model from model_path
def eval_wrapper(model_cfg: ModelArgs, data_cfg: DatasetArgs, train_cfg: TrainingArgs, path: str)->dict: 

        # Create experiment directory
    exp_dir = create_experiment_directory(model_cfg, train_cfg)
    
    # Save experiment configurations
    save_experiment_config(exp_dir, model_cfg, data_cfg, train_cfg)
    
    # Launch WandB run if enabled
    wandb_run_name = launch_wandb_run(model_cfg, data_cfg, train_cfg, exp_dir)

    # Set seeds
    random.seed(data_cfg.seed)
    torch.manual_seed(data_cfg.seed)

    # Create dataset and tokenizer
    print("Creating Eval dataset...")
    dataset_params = asdict(data_cfg)
    dataset_params.pop('extra', None)
    val_set = AssemblyDataset(**dataset_params)
    tokenizer = val_set.tokenizer
    model_cfg.vocab_size, model_cfg.pad_token_id = val_set.vocab_size, tokenizer.pad_token_id
    pad_collate = PadCollate(pad_id=tokenizer.pad_token_id)
    val_loader = DataLoader(val_set, batch_size=train_cfg.batch_size, shuffle=False, collate_fn=pad_collate)
    
    print(f"Val: {len(val_set)}. Vocab: {model_cfg.vocab_size}.")

    # Initialize model and optimizer
    if model_cfg.model_type == 'LoopedGPT':
        model = LoopedGPT(model_cfg).to(train_cfg.device)
    elif model_cfg.model_type == 'GPT':
        model = GPT(model_cfg).to(train_cfg.device)
    else:
        raise ValueError(f"Unsupported model_type: {model_cfg.model_type}")

    # Load the ckpt onto the same device as the model
    ckpt = torch.load(path, map_location=train_cfg.device)

    if isinstance(ckpt, dict):
        model.load_state_dict(ckpt["model_state_dict"], strict=True)

    else:
        # file is a bare state‑dict (torch.save(model.state_dict()))
        model.load_state_dict(ckpt, strict=True)

    model.eval() 
    print(f"Loaded weights from {path}")
    metrics = evaluate(model, val_loader, train_cfg, tokenizer)
    return metrics


@torch.no_grad()
def evaluate(model, loader: DataLoader, config: TrainingArgs, tokenizer: AssemblyTokenizer) -> Dict[str, float]:
    model.eval()
    losses = []
    total_tokens = 0
    correct_tokens = 0
    total_samples = 0
    correct_samples = 0
    
    for _ in range(config.eval_iters):
        try:
            batch = next(iter(loader))
        except StopIteration:
            break
        batch = batch.to(config.device)
        labels = create_loss_mask(batch, tokenizer)

        # TODO: add configurability for non-constant iterations/custom iteration count at eval time
        outputs = model(batch[:, :-1], labels)
        if len(outputs) == 3:
            logits, loss, _ = outputs
        else:
            logits, loss = outputs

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

    model.train()
    
    metrics = {
        'val_loss': sum(losses) / len(losses) if losses else float('inf'),
        'val_perplexity': math.exp(sum(losses) / len(losses)) if losses else float('inf'),
        'val_token_accuracy': correct_tokens / total_tokens if total_tokens > 0 else 0.0,
        'val_sequence_accuracy': correct_samples / total_samples if total_samples > 0 else 0.0
    }
    
    return metrics


def train(model_cfg: ModelArgs, data_cfg: DatasetArgs, train_cfg: TrainingArgs):
    """Enhanced training function with experiment management."""
    
    # Create experiment directory
    exp_dir = create_experiment_directory(model_cfg, train_cfg)
    
    # Save experiment configurations
    save_experiment_config(exp_dir, model_cfg, data_cfg, train_cfg)
    
    # Launch WandB run if enabled
    wandb_run_name = launch_wandb_run(model_cfg, data_cfg, train_cfg, exp_dir)

    # Set seeds
    random.seed(data_cfg.seed)
    torch.manual_seed(data_cfg.seed)

    # Create dataset and tokenizer
    print("Creating dataset...")
    dataset_params = asdict(data_cfg)
    dataset_params.pop('extra', None)
    dataset = AssemblyDataset(**dataset_params)
    tokenizer = dataset.tokenizer
    model_cfg.vocab_size, model_cfg.pad_token_id = dataset.vocab_size, tokenizer.pad_token_id

    # Split dataset
    train_size = int(train_cfg.train_split * len(dataset))
    train_set, val_set = random_split(dataset, [train_size, len(dataset) - train_size])
    pad_collate = PadCollate(pad_id=tokenizer.pad_token_id)
    train_loader = DataLoader(train_set, batch_size=train_cfg.batch_size, shuffle=True, collate_fn=pad_collate)
    val_loader = DataLoader(val_set, batch_size=train_cfg.batch_size, shuffle=False, collate_fn=pad_collate)
    
    print(f"Data: {len(dataset)} samples. Train: {len(train_set)}, Val: {len(val_set)}. Vocab: {model_cfg.vocab_size}.")

    # Initialize model and optimizer
    effective_n_layers_for_lr = model_cfg.n_layers
    if model_cfg.model_type == 'LoopedGPT':
        assert all(p is not None for p in [model_cfg.loop_start_layer, model_cfg.loop_end_layer, model_cfg.k])
        start, end = model_cfg.loop_start_layer, model_cfg.loop_end_layer
        print(f"Using LoopedGPT. Original n_layers: {model_cfg.n_layers}. Effective layers for LR schedule: {effective_n_layers_for_lr}")
        model = LoopedGPT(model_cfg).to(train_cfg.device)
    elif model_cfg.model_type == 'GPT':
        print(f"Using standard GPT with {model_cfg.n_layers} layers")
        model = GPT(model_cfg).to(train_cfg.device)
    else:
        raise ValueError(f"Unsupported model_type: {model_cfg.model_type}")

    optimizer = optim.AdamW(
        model.parameters(), 
        lr=train_cfg.learning_rate / effective_n_layers_for_lr,
        weight_decay=train_cfg.weight_decay, 
        betas=(train_cfg.beta1, train_cfg.beta2)
    )
    
    model_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Model: {model_params:,} params. Training on {train_cfg.device}.")
    
    # Log model architecture to WandB
    if train_cfg.use_wandb and wandb_run_name:
        wandb.log({"model_parameters": model_params})

    # Training loop setup
    iter_num = 0
    best_val_loss = float('inf')
    data_iter = iter(train_loader)
    start_time = time.time()
    
    # Training metrics tracking
    train_losses = []
    train_accuracies = []
    
    print("Starting training...")
    print(f"Experiment directory: {exp_dir}")
    
    while iter_num < train_cfg.max_iters:
        # Update learning rate
        current_lr = get_lr(iter_num, train_cfg)  # or your desired mode

        for pg in optimizer.param_groups:
            pg['lr'] = current_lr

        # Evaluation
        if iter_num > 0 and iter_num % train_cfg.eval_interval == 0:
            print(f"\nEvaluating at iteration {iter_num}...")
            val_metrics = evaluate(model, val_loader, train_cfg, tokenizer)
            
            # Console logging
            print(f"Iter {iter_num:6d} | Val Loss: {val_metrics['val_loss']:.4f} | "
                  f"Val PPL: {val_metrics['val_perplexity']:.2f} | "
                  f"Val token Acc: {val_metrics['val_token_accuracy']:.3f} | "
                  f"Val sequence Acc: {val_metrics['val_sequence_accuracy']:.3f} | "
                  f"LR: {current_lr:.2e}")
            
            # WandB logging
            if train_cfg.use_wandb and wandb_run_name:
                log_dict = {
                    "iteration": iter_num,
                    "learning_rate": current_lr,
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
            print('Starting a new epoch.')
            data_iter = iter(train_loader)
            batch = next(data_iter)

        batch = batch.to(train_cfg.device)
        labels = create_loss_mask(batch, tokenizer)
        
        # Forward pass
        optimizer.zero_grad(set_to_none=True)
        
        if model_cfg.model_type == 'LoopedGPT':
            logits, loss, num_iterations = model(batch[:, :-1], labels)
        else:
            logits, loss = model(batch[:, :-1], labels)

        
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
            print(f"Iter {iter_num:6d} | Train Loss: {loss.item():.4f} | "
                  f"Train Acc: {train_accuracy:.3f} | "
                  f"LR: {current_lr:.2e} | "
                  f"Elapsed: {elapsed_time:.2f}s")
            
            # Real-time WandB logging for training metrics
            if train_cfg.use_wandb and wandb_run_name:
                wandb.log({
                    "iteration": iter_num,
                    "train_loss_step": loss.item(),
                    "train_accuracy_step": train_accuracy,
                    "learning_rate": current_lr,
                    "grad_norm": grad_norm,
                    "elapsed_time": elapsed_time
                })
        
        # Save regular checkpoint
        if iter_num > 0 and iter_num % train_cfg.save_every == 0:
            save_checkpoint(model, optimizer, model_cfg, iter_num, 
                          {'train_loss': loss.item(), 'train_accuracy': train_accuracy}, 
                          exp_dir, False, train_cfg)
            
        iter_num += 1

    # Final evaluation
    print("\nFinal evaluation...")
    final_val_metrics = evaluate(model, val_loader, train_cfg, tokenizer)
    print(f"Final Val Loss: {final_val_metrics['val_loss']:.4f} | "
          f"Final Val PPL: {final_val_metrics['val_perplexity']:.2f} | "
          f"Final Val token Acc: {final_val_metrics['val_token_accuracy']:.3f} | "
          f"Final Val sequence Acc: {final_val_metrics['val_sequence_accuracy']:.3f}")

    # Save final checkpoint
    save_checkpoint(model, optimizer, model_cfg, iter_num, final_val_metrics, 
                   exp_dir, False, train_cfg)

    if train_cfg.use_wandb and wandb_run_name:
        # Log final metrics
        final_log = {f"final_{k}": v for k, v in final_val_metrics.items()}
        final_log["training_completed"] = True
        wandb.log(final_log)
        
        # Save model artifact
        artifact = wandb.Artifact(f"model-{wandb.run.id}", type="model")
        artifact.add_file(os.path.join(exp_dir, "checkpoints", "best_model.pth"))
        wandb.log_artifact(artifact)
        
        wandb.finish()
    
    print(f"Training completed. Experiment saved to: {exp_dir}")
    return model, final_val_metrics, exp_dir
