"""Data generation and loading for template task."""

import torch
import numpy as np
from torch.utils.data import Dataset, DataLoader
from typing import Tuple, Dict, Any

from .configs import DatasetArgs


class TemplateDataset(Dataset):
    """Template dataset class - implement your task-specific data generation here."""
    
    def __init__(self, args: DatasetArgs, split: str = "train"):
        """
        Initialize the template dataset.
        
        Args:
            args: Dataset configuration
            split: Dataset split ("train" or "val")
        """
        self.args = args
        self.split = split
        
        # Set random seed for reproducibility
        np.random.seed(args.seed)
        torch.manual_seed(args.seed)
        
        # Generate data
        self.data = self._generate_data()
        
    def _generate_data(self) -> Dict[str, torch.Tensor]:
        """Generate task-specific data. Override this method for your task."""
        # Template implementation - replace with your task logic
        num_samples = int(self.args.num_samples * self.args.train_split) if self.split == "train" else int(self.args.num_samples * (1 - self.args.train_split))
        
        # Example: random sequences for a dummy task
        inputs = torch.randint(0, self.args.vocab_size, (num_samples, self.args.sequence_length))
        targets = torch.randint(0, self.args.vocab_size, (num_samples, self.args.sequence_length))
        
        return {
            "inputs": inputs,
            "targets": targets
        }
    
    def __len__(self) -> int:
        """Return the size of the dataset."""
        return len(self.data["inputs"])
    
    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        """Get a single item from the dataset."""
        return self.data["inputs"][idx], self.data["targets"][idx]


def create_dataloaders(args: DatasetArgs, batch_size: int, device: str) -> Tuple[DataLoader, DataLoader]:
    """
    Create train and validation data loaders.
    
    Args:
        args: Dataset configuration
        batch_size: Batch size for data loaders
        device: Device to load data to
        
    Returns:
        Tuple of (train_loader, val_loader)
    """
    # Create datasets
    train_dataset = TemplateDataset(args, split="train")
    val_dataset = TemplateDataset(args, split="val")
    
    # Create data loaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        pin_memory=(device == "cuda"),
        num_workers=0  # Set to > 0 if you have multiprocessing issues
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        pin_memory=(device == "cuda"),
        num_workers=0
    )
    
    return train_loader, val_loader


def get_vocab_size(args: DatasetArgs) -> int:
    """Get the vocabulary size for the task."""
    return args.vocab_size