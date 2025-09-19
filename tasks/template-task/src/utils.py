"""Utility functions for template task."""

import torch
import torch.nn.functional as F
import numpy as np
from typing import Dict, Any, Tuple


def compute_accuracy(logits: torch.Tensor, targets: torch.Tensor, ignore_index: int = -1) -> float:
    """
    Compute accuracy for classification tasks.
    
    Args:
        logits: Model predictions [batch_size, seq_len, vocab_size]
        targets: Ground truth labels [batch_size, seq_len]
        ignore_index: Index to ignore in accuracy computation
        
    Returns:
        Accuracy as a float between 0 and 1
    """
    predictions = torch.argmax(logits, dim=-1)
    
    if ignore_index is not None:
        mask = (targets != ignore_index)
        correct = (predictions == targets) & mask
        total = mask.sum()
    else:
        correct = (predictions == targets)
        total = torch.numel(targets)
    
    if total == 0:
        return 0.0
    
    return correct.sum().item() / total.item()


def compute_perplexity(loss: float) -> float:
    """
    Compute perplexity from cross-entropy loss.
    
    Args:
        loss: Cross-entropy loss value
        
    Returns:
        Perplexity value
    """
    return np.exp(loss)


def evaluate_model(model, dataloader, device: str, max_eval_iters: int = None) -> Dict[str, float]:
    """
    Evaluate model on a dataset.
    
    Args:
        model: Model to evaluate
        dataloader: DataLoader for evaluation data
        device: Device to run evaluation on
        max_eval_iters: Maximum number of evaluation iterations
        
    Returns:
        Dictionary with evaluation metrics
    """
    model.eval()
    total_loss = 0.0
    total_accuracy = 0.0
    num_batches = 0
    
    with torch.no_grad():
        for i, (inputs, targets) in enumerate(dataloader):
            if max_eval_iters is not None and i >= max_eval_iters:
                break
                
            inputs = inputs.to(device)
            targets = targets.to(device)
            
            # Forward pass
            logits, loss, *_ = model(inputs, targets)
            
            # Accumulate metrics
            total_loss += loss.item()
            total_accuracy += compute_accuracy(logits, targets)
            num_batches += 1
    
    if num_batches == 0:
        return {"loss": float('inf'), "accuracy": 0.0, "perplexity": float('inf')}
    
    avg_loss = total_loss / num_batches
    avg_accuracy = total_accuracy / num_batches
    perplexity = compute_perplexity(avg_loss)
    
    return {
        "loss": avg_loss,
        "accuracy": avg_accuracy,
        "perplexity": perplexity
    }


def format_metrics(metrics: Dict[str, float], prefix: str = "") -> str:
    """
    Format metrics dictionary for logging.
    
    Args:
        metrics: Dictionary of metric names and values
        prefix: Optional prefix for metric names
        
    Returns:
        Formatted string
    """
    formatted = []
    for key, value in metrics.items():
        if isinstance(value, float):
            formatted.append(f"{prefix}{key}: {value:.4f}")
        else:
            formatted.append(f"{prefix}{key}: {value}")
    
    return " | ".join(formatted)


def save_checkpoint(model, optimizer, scheduler, step: int, loss: float, save_path: str) -> None:
    """
    Save model checkpoint.
    
    Args:
        model: Model to save
        optimizer: Optimizer state
        scheduler: Learning rate scheduler state
        step: Current training step
        loss: Current loss value
        save_path: Path to save checkpoint
    """
    checkpoint = {
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'scheduler_state_dict': scheduler.state_dict() if scheduler else None,
        'step': step,
        'loss': loss,
    }
    
    torch.save(checkpoint, save_path)


def load_checkpoint(model, optimizer, scheduler, checkpoint_path: str, device: str) -> Tuple[int, float]:
    """
    Load model checkpoint.
    
    Args:
        model: Model to load state into
        optimizer: Optimizer to load state into
        scheduler: Learning rate scheduler to load state into
        checkpoint_path: Path to checkpoint file
        device: Device to load checkpoint to
        
    Returns:
        Tuple of (step, loss) from checkpoint
    """
    checkpoint = torch.load(checkpoint_path, map_location=device)
    
    model.load_state_dict(checkpoint['model_state_dict'])
    optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
    
    if scheduler and checkpoint.get('scheduler_state_dict'):
        scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
    
    return checkpoint['step'], checkpoint['loss']