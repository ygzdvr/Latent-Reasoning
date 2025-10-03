#!/usr/bin/env python3
"""
Evaluation script for locally saved models.
"""

import argparse
import json
from pathlib import Path
import torch
import matplotlib.pyplot as plt
from functools import partial
from tqdm import tqdm

from src.datagen import get_dataset
from src.utils import pad_collate, compute_metrics, ce_loss, sequence_accuracy, token_accuracy
from src.configs import ModelArgs, DatasetArgs, TrainingArgs
from models.looped_model import LoopedGPT
from torch.utils.data import DataLoader


def load_model_from_experiment(exp_dir, checkpoint_name="best_model.pt"):
    """Load model from experiment directory."""
    exp_dir = Path(exp_dir)
    checkpoint_path = exp_dir / "checkpoints" / checkpoint_name
    
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")
    
    # Load checkpoint
    checkpoint = torch.load(checkpoint_path, map_location='cpu')
    config = checkpoint['config']
    
    # Recreate model
    from dataclasses import dataclass
    
    @dataclass
    class LoopedModelConfig:
        d_model: int = config['d_model']
        n_heads: int = config['n_heads']
        n_layers: int = config['n_layers']
        vocab_size: int = config['n_vocab']
        max_len: int = config['max_len']
        rope_base: float = config['rope_base']
        dropout_rate: float = config['dropout_rate']
        n_recurrences: int = config['n_recurrences']
        loop_start_layer: int = 3  # Default from train.py
        loop_end_layer: int = 9    # Default from train.py
        k: int = config['n_recurrences']
        adapter_init_identity: bool = False
    
    model_config = LoopedModelConfig()
    
    class LoopedModel(torch.nn.Module):
        def __init__(self, config):
            super().__init__()
            self.gpt = LoopedGPT(config)
            self.num_parameters = sum(p.numel() for p in self.parameters())
            
        def forward(self, input_ids):
            logits, _, num_iterations = self.gpt(input_ids)
            return logits
    
    model = LoopedModel(model_config)
    model.load_state_dict(checkpoint['model_state_dict'])
    
    return model, checkpoint


def plot_metrics_from_experiment(exp_dir):
    """Plot metrics from saved experiment."""
    exp_dir = Path(exp_dir)
    metrics_path = exp_dir / "logs" / "metrics.json"
    
    if not metrics_path.exists():
        print(f"Metrics file not found: {metrics_path}")
        return
    
    with open(metrics_path, 'r') as f:
        metrics = json.load(f)
    
    # Create plots directory if it doesn't exist
    plots_dir = exp_dir / "evaluation_plots"
    plots_dir.mkdir(exist_ok=True)
    
    # Plot training curves
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    
    # Training and validation loss
    if 'train_loss' in metrics and 'val_loss' in metrics:
        epochs = metrics.get('epochs', range(len(metrics['train_loss'])))
        if len(metrics['train_loss']) > 0:
            axes[0, 0].plot(epochs[:len(metrics['train_loss'])], metrics['train_loss'], 'b-', label='Train', alpha=0.7)
        if len(metrics['val_loss']) > 0:
            axes[0, 0].plot(epochs[:len(metrics['val_loss'])], metrics['val_loss'], 'r-', label='Val', alpha=0.7)
        axes[0, 0].set_title('Loss')
        axes[0, 0].set_xlabel('Epoch')
        axes[0, 0].set_ylabel('Loss')
        axes[0, 0].legend()
        axes[0, 0].grid(True, alpha=0.3)
    
    # Sequence accuracy
    if 'train_sequence_accuracy' in metrics and 'val_sequence_accuracy' in metrics:
        epochs = metrics.get('epochs', range(len(metrics['train_sequence_accuracy'])))
        if len(metrics['train_sequence_accuracy']) > 0:
            axes[0, 1].plot(epochs[:len(metrics['train_sequence_accuracy'])], metrics['train_sequence_accuracy'], 'b-', label='Train', alpha=0.7)
        if len(metrics['val_sequence_accuracy']) > 0:
            axes[0, 1].plot(epochs[:len(metrics['val_sequence_accuracy'])], metrics['val_sequence_accuracy'], 'r-', label='Val', alpha=0.7)
        axes[0, 1].set_title('Sequence Accuracy')
        axes[0, 1].set_xlabel('Epoch')
        axes[0, 1].set_ylabel('Accuracy')
        axes[0, 1].legend()
        axes[0, 1].grid(True, alpha=0.3)
    
    # Token accuracy
    if 'train_token_accuracy' in metrics and 'val_token_accuracy' in metrics:
        epochs = metrics.get('epochs', range(len(metrics['train_token_accuracy'])))
        if len(metrics['train_token_accuracy']) > 0:
            axes[1, 0].plot(epochs[:len(metrics['train_token_accuracy'])], metrics['train_token_accuracy'], 'b-', label='Train', alpha=0.7)
        if len(metrics['val_token_accuracy']) > 0:
            axes[1, 0].plot(epochs[:len(metrics['val_token_accuracy'])], metrics['val_token_accuracy'], 'r-', label='Val', alpha=0.7)
        axes[1, 0].set_title('Token Accuracy')
        axes[1, 0].set_xlabel('Epoch')
        axes[1, 0].set_ylabel('Accuracy')
        axes[1, 0].legend()
        axes[1, 0].grid(True, alpha=0.3)
    
    # Best validation accuracy
    if 'val_best_sequence_accuracy' in metrics:
        epochs = metrics.get('epochs', range(len(metrics['val_best_sequence_accuracy'])))
        if len(metrics['val_best_sequence_accuracy']) > 0:
            axes[1, 1].plot(epochs[:len(metrics['val_best_sequence_accuracy'])], metrics['val_best_sequence_accuracy'], 'g-', label='Best Val Acc', alpha=0.7)
        axes[1, 1].set_title('Best Validation Accuracy')
        axes[1, 1].set_xlabel('Epoch')
        axes[1, 1].set_ylabel('Best Accuracy')
        axes[1, 1].legend()
        axes[1, 1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(plots_dir / 'evaluation_summary.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"Evaluation plots saved to {plots_dir}")


def evaluate_model(exp_dir, dataset_config=None, checkpoint_name="best_model.pt"):
    """Evaluate a model from experiment directory."""
    exp_dir = Path(exp_dir)
    
    # Load model
    model, checkpoint = load_model_from_experiment(exp_dir, checkpoint_name)
    config = checkpoint['config']
    
    print(f"Loaded model from epoch {checkpoint['epoch']}")
    print(f"Best validation accuracy: {checkpoint['best_val_acc']:.4f}")
    
    # Load dataset (use config from checkpoint if not provided)
    if dataset_config is None:
        from src.datagen import get_dataset
        datadict = get_dataset(
            group=config['group'],
            k=config['k'],
            strict_len=config.get('strict_len', False),
            train_size=config.get('train_size', 0.8),
            supervised=config.get('tagging', True),
            max_samples=config.get('max_samples', None)
        )
    else:
        datadict = get_dataset(
            group=dataset_config.group,
            k=dataset_config.k,
            strict_len=dataset_config.strict_len,
            train_size=dataset_config.train_size,
            supervised=dataset_config.supervised,
            max_samples=dataset_config.max_samples
        )
    
    dataset = datadict["dataset"]
    tokenizer = datadict["tokenizer"]
    collate_fn = partial(pad_collate, pad_token_id=tokenizer.pad_token_id)
    
    # Create test dataloader
    if config.get('train_size', 0.8) < 1:
        test_dataset = dataset["test"]
    else:
        test_dataset = dataset
    
    test_dataloader = DataLoader(
        test_dataset,
        shuffle=False,
        batch_size=32,
        collate_fn=collate_fn,
    )
    
    # Evaluate
    model.eval()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = model.to(device)
    
    metric_fns = {
        "loss": ce_loss,
        "sequence_accuracy": sequence_accuracy,
        "token_accuracy": token_accuracy,
    }
    
    eval_results = []
    for batch in tqdm(test_dataloader, desc="Evaluating"):
        source = batch["input_ids"].to(device)
        target = batch["labels"].to(device)
        
        with torch.no_grad():
            output = model(source)
        
        eval_results.append(
            compute_metrics(
                [(output.cpu(), target.cpu())],
                prefix="test",
                tokenizer=tokenizer,
                metric_fns=metric_fns,
            )
        )
    
    # Aggregate results
    from src.utils import reduce_metrics
    final_metrics = reduce_metrics(eval_results)
    
    print("\\nEvaluation Results:")
    for key, value in final_metrics.items():
        print(f"  {key}: {value:.4f}")
    
    # Save evaluation results
    eval_dir = exp_dir / "evaluation"
    eval_dir.mkdir(exist_ok=True)
    
    with open(eval_dir / f"evaluation_{checkpoint_name.replace('.pt', '')}.json", 'w') as f:
        json.dump(final_metrics, f, indent=2)
    
    return final_metrics


def main():
    parser = argparse.ArgumentParser(description='Evaluate locally saved models')
    parser.add_argument('exp_dir', help='Path to experiment directory')
    parser.add_argument('--checkpoint', default='best_model.pt', help='Checkpoint filename')
    parser.add_argument('--plot-only', action='store_true', help='Only generate plots from existing metrics')
    
    args = parser.parse_args()
    
    if args.plot_only:
        plot_metrics_from_experiment(args.exp_dir)
    else:
        evaluate_model(args.exp_dir, checkpoint_name=args.checkpoint)
        plot_metrics_from_experiment(args.exp_dir)


if __name__ == "__main__":
    main()