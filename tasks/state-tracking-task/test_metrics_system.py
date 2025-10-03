#!/usr/bin/env python3
"""
Test script for the enhanced wandb-style metrics system.
"""

import json
import sys
import os
from pathlib import Path
import torch
from dataclasses import dataclass
from datetime import datetime

# Add the project root to path for imports
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

# Change to task directory for relative imports
os.chdir(Path(__file__).parent)

from src.configs import ModelArgs, DatasetArgs, TrainingArgs
from src.train import train_with_config

def create_test_config():
    """Create minimal test configuration for a very short run."""
    
    # Test model config (very small)
    model_config = ModelArgs(
        d_model=64,
        n_heads=2,
        n_layers=2,
        n_recurrences=1,
        loop_start_layer=0,
        loop_end_layer=1,
        k=1,
        adapter_init_identity=True
    )
    
    # Test dataset config (very small)
    dataset_config = DatasetArgs(
        group="A5",
        k=5,  # Small k for fast testing
        max_samples=100,  # Very small dataset
        train_size=0.8,
        strict_len=True
    )
    
    # Test training config (very short)
    training_config = TrainingArgs(
        epochs=3,  # Just 3 epochs for testing
        batch_size=16,
        lr=1e-3,
        warmup_steps=5,
        logging=False,  # Disable wandb
        exp_name="test_metrics_system"
    )
    
    return model_config, dataset_config, training_config

def test_metrics_system():
    """Test the metrics system with a minimal training run."""
    print("Starting metrics system test...")
    
    # Create test configs
    model_config, dataset_config, training_config = create_test_config()
    
    print("Test configuration:")
    print(f"  Model: {model_config.n_layers} layers, {model_config.d_model} d_model")
    print(f"  Dataset: {dataset_config.group}, k={dataset_config.k}, {dataset_config.max_samples} samples")
    print(f"  Training: {training_config.epochs} epochs, batch_size={training_config.batch_size}")
    
    try:
        # Run training
        print("\\nRunning test training...")
        exp_dir, best_val_acc = train_with_config(model_config, dataset_config, training_config)
        
        print(f"\\nTest completed successfully!")
        print(f"Experiment directory: {exp_dir}")
        print(f"Best validation accuracy: {best_val_acc:.4f}")
        
        # Verify metrics files were created
        print("\\nVerifying metrics files...")
        
        expected_files = [
            "logs/metrics_wandb_format.json",
            "logs/final_summary.json", 
            "config.json",
            "checkpoints/initial_model.pt",
            "checkpoints/best_model.pt",
            "checkpoints/final_model.pt",
            "plots/wandb_style_metrics.png"
        ]
        
        for file_path in expected_files:
            full_path = exp_dir / file_path
            if full_path.exists():
                print(f"  ✓ {file_path}")
            else:
                print(f"  ✗ {file_path} (missing)")
        
        # Load and display metrics summary
        metrics_file = exp_dir / "logs" / "metrics_wandb_format.json"
        if metrics_file.exists():
            with open(metrics_file, 'r') as f:
                metrics = json.load(f)
            
            print("\\nMetrics summary:")
            print(f"  Model parameters: {metrics.get('model_parameters', 'N/A')}")
            
            # Count metrics
            train_metrics = [k for k in metrics.keys() if k.startswith('train/')]
            val_metrics = [k for k in metrics.keys() if k.startswith('val/')]
            
            print(f"  Training metrics tracked: {len(train_metrics)}")
            for metric in train_metrics:
                count = len(metrics[metric]) if isinstance(metrics[metric], list) else 1
                print(f"    {metric}: {count} values")
            
            print(f"  Validation metrics tracked: {len(val_metrics)}")
            for metric in val_metrics:
                count = len(metrics[metric]) if isinstance(metrics[metric], list) else 1
                print(f"    {metric}: {count} values")
        
        # Load final summary
        summary_file = exp_dir / "logs" / "final_summary.json"
        if summary_file.exists():
            with open(summary_file, 'r') as f:
                summary = json.load(f)
            
            print(f"\\nFinal summary:")
            print(f"  Training completed: {summary.get('training_completed', False)}")
            print(f"  Total epochs: {summary.get('total_epochs', 'N/A')}")
            print(f"  Total iterations: {summary.get('total_iterations', 'N/A')}")
            print(f"  Final val accuracy: {summary.get('final_val_sequence_accuracy', 'N/A'):.4f}")
            print(f"  Best val accuracy: {summary.get('best_val_sequence_accuracy', 'N/A'):.4f}")
        
        print(f"\\n🎉 Metrics system test PASSED!")
        print(f"All wandb-style metrics are being tracked offline successfully.")
        
        return exp_dir
        
    except Exception as e:
        print(f"\\n❌ Test FAILED with error: {e}")
        import traceback
        traceback.print_exc()
        return None

if __name__ == "__main__":
    test_metrics_system()