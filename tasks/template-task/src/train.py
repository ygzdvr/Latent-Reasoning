"""Training implementation for template task."""

import os
import time
import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from typing import Optional
import wandb

# Import shared model components
from models.base_model import GPT
from models.looped_model import LoopedGPT
from models.configs import ModelArgs

# Import task-specific components
from .configs import DatasetArgs, TrainingArgs
from .datagen import create_dataloaders, get_vocab_size
from .utils import evaluate_model, format_metrics, save_checkpoint


def get_model(model_args: ModelArgs) -> nn.Module:
    """
    Create model based on configuration.
    
    Args:
        model_args: Model configuration
        
    Returns:
        Initialized model
    """
    # Determine if this is a looped model
    is_looped = (
        hasattr(model_args, 'k') and model_args.k is not None and
        hasattr(model_args, 'loop_start_layer') and model_args.loop_start_layer is not None and
        hasattr(model_args, 'loop_end_layer') and model_args.loop_end_layer is not None
    )
    
    if is_looped:
        model = LoopedGPT(model_args)
    else:
        model = GPT(model_args)
    
    return model


def get_lr(step: int, args: TrainingArgs) -> float:
    """
    Calculate learning rate based on step and schedule.
    
    Args:
        step: Current training step
        args: Training configuration
        
    Returns:
        Learning rate for current step
    """
    if not args.decay_lr:
        return args.learning_rate
    
    # Warmup phase
    if step < args.warmup_iters:
        return args.learning_rate * step / args.warmup_iters
    
    # Decay phase
    if step > args.lr_decay_iters:
        return args.min_lr
    
    # Cosine decay
    decay_ratio = (step - args.warmup_iters) / (args.lr_decay_iters - args.warmup_iters)
    coeff = 0.5 * (1.0 + torch.cos(torch.pi * decay_ratio))
    return args.min_lr + coeff * (args.learning_rate - args.min_lr)


def train(model_args: ModelArgs, dataset_args: DatasetArgs, training_args: TrainingArgs) -> None:
    """
    Main training function.
    
    Args:
        model_args: Model configuration
        dataset_args: Dataset configuration
        training_args: Training configuration
    """
    # Set up device
    device = training_args.device
    print(f"Using device: {device}")
    
    # Update model vocab size based on dataset
    model_args.vocab_size = get_vocab_size(dataset_args)
    
    # Create data loaders
    print("Creating data loaders...")
    train_loader, val_loader = create_dataloaders(
        dataset_args, 
        training_args.batch_size, 
        device
    )
    
    # Create model
    print("Initializing model...")
    model = get_model(model_args).to(device)
    
    # Print model info
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Model has {n_params:,} trainable parameters")
    
    # Create optimizer
    optimizer = AdamW(
        model.parameters(),
        lr=training_args.learning_rate,
        weight_decay=training_args.weight_decay,
        betas=(training_args.beta1, training_args.beta2)
    )
    
    # Create learning rate scheduler if needed
    scheduler = None
    if training_args.decay_lr and training_args.lr_decay_iters > 0:
        scheduler = CosineAnnealingLR(optimizer, T_max=training_args.lr_decay_iters)
    
    # Initialize wandb if enabled
    if training_args.use_wandb:
        wandb.init(
            project=training_args.wandb_project,
            entity=training_args.wandb_entity,
            name=training_args.wandb_run_name,
            tags=training_args.wandb_tags,
            notes=training_args.wandb_notes,
            config={
                "model": model_args.__dict__,
                "dataset": dataset_args.__dict__,
                "training": training_args.__dict__
            }
        )
    
    # Create save directory
    os.makedirs(training_args.save_path, exist_ok=True)
    
    # Training loop
    model.train()
    step = 0
    start_time = time.time()
    
    print("Starting training...")
    
    for epoch in range(1000):  # Large number, will exit based on max_iters
        for batch_idx, (inputs, targets) in enumerate(train_loader):
            if step >= training_args.max_iters:
                break
            
            # Move data to device
            inputs = inputs.to(device)
            targets = targets.to(device)
            
            # Update learning rate
            if not scheduler:
                lr = get_lr(step, training_args)
                for param_group in optimizer.param_groups:
                    param_group['lr'] = lr
            
            # Forward pass
            logits, loss, *extra_outputs = model(inputs, targets)
            
            # Backward pass
            optimizer.zero_grad()
            loss.backward()
            
            # Gradient clipping
            if training_args.grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), training_args.grad_clip)
            
            optimizer.step()
            
            if scheduler:
                scheduler.step()
            
            # Logging
            if step % training_args.log_interval == 0:
                elapsed = time.time() - start_time
                current_lr = optimizer.param_groups[0]['lr']
                
                log_msg = f"Step {step:5d} | Loss {loss.item():.4f} | LR {current_lr:.6f} | Time {elapsed:.1f}s"
                
                # Add extra outputs (e.g., num_iterations for looped models)
                if extra_outputs:
                    for i, output in enumerate(extra_outputs):
                        if hasattr(output, 'item'):
                            log_msg += f" | Extra{i} {output.item():.2f}"
                        else:
                            log_msg += f" | Extra{i} {output}"
                
                print(log_msg)
                
                if training_args.use_wandb:
                    log_dict = {
                        "train/loss": loss.item(),
                        "train/lr": current_lr,
                        "step": step
                    }
                    
                    # Log extra outputs
                    for i, output in enumerate(extra_outputs):
                        if hasattr(output, 'item'):
                            log_dict[f"train/extra_{i}"] = output.item()
                    
                    wandb.log(log_dict)
            
            # Evaluation
            if step % training_args.eval_interval == 0 and step > 0:
                print(f"Evaluating at step {step}...")
                val_metrics = evaluate_model(model, val_loader, device, training_args.eval_iters)
                
                eval_msg = f"Eval | {format_metrics(val_metrics, 'val/')}"
                print(eval_msg)
                
                if training_args.use_wandb:
                    wandb_metrics = {f"val/{k}": v for k, v in val_metrics.items()}
                    wandb_metrics["step"] = step
                    wandb.log(wandb_metrics)
                
                model.train()  # Switch back to training mode
            
            # Save checkpoint
            if step % training_args.save_every == 0 and step > 0:
                checkpoint_path = os.path.join(training_args.save_path, f"checkpoint_step_{step}.pt")
                save_checkpoint(model, optimizer, scheduler, step, loss.item(), checkpoint_path)
                print(f"Saved checkpoint to {checkpoint_path}")
            
            step += 1
        
        if step >= training_args.max_iters:
            break
    
    # Final evaluation
    print("Final evaluation...")
    final_metrics = evaluate_model(model, val_loader, device)
    print(f"Final | {format_metrics(final_metrics, 'final/')}")
    
    if training_args.use_wandb:
        final_wandb_metrics = {f"final/{k}": v for k, v in final_metrics.items()}
        wandb.log(final_wandb_metrics)
    
    # Save final model
    final_checkpoint_path = os.path.join(training_args.save_path, "final_model.pt")
    save_checkpoint(model, optimizer, scheduler, step, loss.item(), final_checkpoint_path)
    print(f"Saved final model to {final_checkpoint_path}")
    
    if training_args.use_wandb:
        wandb.finish()
    
    print("Training completed!")