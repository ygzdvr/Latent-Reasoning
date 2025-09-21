"""
Utility functions to replace sfirah dependencies.
"""
import torch
import torch.nn.functional as F
from typing import Dict, List, Any, Callable, Optional, Union
from enum import Enum
from torch import Tensor
from torch.optim.lr_scheduler import LinearLR, CosineAnnealingLR, SequentialLR
from transformers import PreTrainedTokenizerFast


class SpecialTokens(Enum):
    """Special tokens for tokenizer."""

    PAD = "[PAD]"
    BOS = "[BOS]"
    UNK = "[UNK]"
    EOS = "[EOS]"
    SEP = "[SEP]"
    CLS = "[CLS]"
    MASK = "[MASK]"

    @classmethod
    def values(cls):
        """Return a list of the string values of each special token."""
        return list(map(lambda c: c.value, cls))


def tokenize(
    example: dict[str, Tensor],
    tokenizer: PreTrainedTokenizerFast,
    supervised: bool,
) -> dict[str, Tensor]:
    """Tokenize inputs."""
    tokenized = tokenizer(
        example["input"],
        return_tensors="pt",
        padding=True,
    )
    tokenized.pop("attention_mask", None)

    # If output is not supervised (e.g., for MLPs) then we only keep the final target
    # value since its sequence classification, not token classification.
    tokenized["labels"] = tokenizer(
        example["target"],
        return_tensors="pt",
        padding=True,
    )["input_ids"]
    if not supervised:
        tokenized["labels"] = tokenized["labels"][:, -1]

    return tokenized


def ce_loss(predictions: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    """Cross-entropy loss function."""
    return F.cross_entropy(predictions.view(-1, predictions.size(-1)), targets.view(-1))


def token_accuracy(predictions: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    """Token-level accuracy."""
    pred_tokens = predictions.argmax(dim=-1)
    correct = (pred_tokens == targets).float()
    return correct.mean()


def sequence_accuracy(predictions: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    """Sequence-level accuracy - all tokens in sequence must be correct."""
    pred_tokens = predictions.argmax(dim=-1)
    correct_per_token = (pred_tokens == targets).float()
    # Sequence is correct if all tokens are correct
    correct_sequences = correct_per_token.prod(dim=-1)
    return correct_sequences.mean()


def reduce_metrics(metrics_list: List[Dict[str, Any]]) -> Dict[str, float]:
    """Reduce a list of metric dictionaries to mean values."""
    if not metrics_list:
        return {}
    
    reduced = {}
    for key in metrics_list[0].keys():
        values = [m[key] for m in metrics_list if key in m]
        if values and isinstance(values[0], (int, float, torch.Tensor)):
            if isinstance(values[0], torch.Tensor):
                values = [v.item() if v.numel() == 1 else v for v in values]
            reduced[key] = sum(values) / len(values)
        else:
            reduced[key] = values[-1] if values else None
    
    return reduced


def pad_collate(
    samples: List[Dict[str, Tensor]], pad_token_id: int
) -> Dict[str, Tensor]:
    """Collate function for DataLoader.

    Performs channel-wise padding of the inputs and targets.
    """
    # Only pad `labels` if len(labels) > 1,
    channels_to_pad = ["input_ids"]
    if samples[0]["labels"].dim() > 0:
        channels_to_pad.append("labels")

    max_lens = {}
    for c in channels_to_pad:
        max_lens[c] = max([s[c].shape[0] for s in samples])

    for s in samples:
        for c in channels_to_pad:
            if max_lens[c] > s[c].shape[0]:
                s[c] = F.pad(s[c], (0, max_lens[c] - s[c].shape[0]), value=pad_token_id)

    collated = {
        "input_ids": torch.stack([s["input_ids"] for s in samples]),
        "labels": torch.stack([s["labels"] for s in samples]),
    }

    return collated


def detach_and_pad(data: List[tuple], pad_token_id: int) -> Dict[str, Tensor]:
    """Detach and pad prediction/target pairs."""
    predictions = []
    targets = []
    
    for pred, target in data:
        predictions.append(pred.detach().cpu())
        targets.append(target.detach().cpu())
    
    # Find max lengths
    max_pred_len = max(p.shape[1] for p in predictions)
    max_target_len = max(t.shape[0] for t in targets)
    
    # Pad predictions
    padded_preds = []
    for pred in predictions:
        if pred.shape[1] < max_pred_len:
            pad_size = max_pred_len - pred.shape[1]
            pred = F.pad(pred, (0, 0, 0, pad_size), value=pad_token_id)
        padded_preds.append(pred)
    
    # Pad targets
    padded_targets = []
    for target in targets:
        if target.shape[0] < max_target_len:
            pad_size = max_target_len - target.shape[0]
            target = F.pad(target, (0, pad_size), value=pad_token_id)
        padded_targets.append(target)
    
    return {
        "predictions": torch.cat(padded_preds, dim=0),
        "targets": torch.stack(padded_targets)
    }


def compute_metrics(
    data: List[tuple],
    tokenizer: PreTrainedTokenizerFast,
    metric_fns: Dict[str, Callable] = None,
    prefix: Optional[str] = None,
) -> Dict[str, float]:
    """Compute metrics."""
    if metric_fns is None:
        metric_fns = {
            "loss": ce_loss,
            "token_accuracy": token_accuracy,
            "sequence_accuracy": sequence_accuracy,
        }
    
    values_dict = {}

    data_dict = detach_and_pad(data, pad_token_id=tokenizer.pad_token_id)
    predicted_logits = data_dict["predictions"]
    target_tokens = data_dict["targets"]

    prefix_str = "" if prefix is None else f"{prefix}/"
    for metric_name, metric_fn in metric_fns.items():
        try:
            values_dict[prefix_str + metric_name] = metric_fn(
                predicted_logits, target_tokens
            ).item()
        except:
            values_dict[prefix_str + metric_name] = metric_fn(
                predicted_logits, target_tokens
            )

    return values_dict


def create_scheduler(optimizer, scheduler_type: str, warmup_steps: int, total_steps: int, min_lr_ratio: float = 0.1):
    """Create a learning rate scheduler with warmup."""
    if scheduler_type == "none":
        return None
    
    # Warmup scheduler
    warmup_scheduler = LinearLR(
        optimizer, 
        start_factor=0.01,  # Start at 1% of initial LR
        end_factor=1.0,     # End at full LR
        total_iters=warmup_steps
    )
    
    if scheduler_type == "cosine":
        # Cosine annealing after warmup
        main_scheduler = CosineAnnealingLR(
            optimizer, 
            T_max=total_steps - warmup_steps,
            eta_min=optimizer.param_groups[0]['lr'] * min_lr_ratio
        )
    elif scheduler_type == "linear":
        # Linear decay after warmup
        main_scheduler = LinearLR(
            optimizer,
            start_factor=1.0,
            end_factor=min_lr_ratio,
            total_iters=total_steps - warmup_steps
        )
    else:
        raise ValueError(f"Unknown scheduler type: {scheduler_type}")
    
    # Combine warmup and main scheduler
    scheduler = SequentialLR(
        optimizer,
        schedulers=[warmup_scheduler, main_scheduler],
        milestones=[warmup_steps]
    )
    
    return scheduler