"""Main entry point for training state tracking models."""

import argparse
import yaml
import os
import sys
from datetime import datetime

import torch

# Add root directory to sys.path for absolute imports
sys.path.append(os.path.join(os.path.dirname(__file__), '..', '..'))

from src.train import train_with_config
from src.configs import ModelArgs, DatasetArgs, TrainingArgs

def load_config(config_path):
    """Load YAML configuration with support for imports."""
    with open(config_path, 'r') as file:
        config = yaml.safe_load(file)
    
    # If the config has imports, load them first
    if 'imports' in config:
        base_config = {}
        for import_path in config['imports']:
            # Assume import path is relative to the current config file
            abs_import_path = os.path.join(os.path.dirname(config_path), import_path)
            base_config.update(load_config(abs_import_path))
        
        # Merge the base config with the current config
        # The current config overrides the base config
        for key, value in config.items():
            if key != 'imports':
                if isinstance(value, dict) and key in base_config:
                    base_config[key].update(value)
                else:
                    base_config[key] = value
        config = base_config
        
    return config

def main(args):
    """Main training function."""
    # Load configuration from YAML file
    config = load_config(args.config)

    # Extract configurations for model, dataset, and training
    model_config_dict = config.get('model', {})
    dataset_config_dict = config.get('dataset', {})
    training_config_dict = config.get('training', {})
    
    # Add command-line arguments to the configs
    for arg, value in vars(args).items():
        if value is not None and arg != 'config':
            # Don't override config with False values from store_true actions
            if isinstance(value, bool) and not value:
                continue
            # Check which config section the argument belongs to
            if arg in ['group', 'k', 'strict_len', 'train_size', 'tagging', 'max_samples', 'supervised']:
                dataset_config_dict[arg] = value
            elif arg in ['d_model', 'n_heads', 'n_layers', 'dropout_rate', 'rope_base', 'max_len', 
                        'n_recurrences', 'loop_start_layer', 'loop_end_layer', 'adapter_init_identity']:
                model_config_dict[arg] = value
            else:
                training_config_dict[arg] = value

    # Create dataclass instances
    model_args = ModelArgs(**model_config_dict)
    dataset_args = DatasetArgs(**dataset_config_dict)
    training_args = TrainingArgs(**training_config_dict)
    
    # Set up experiment name if not provided
    if training_args.run_name is None:
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        training_args.run_name = f"{timestamp}_{dataset_args.group}_k{dataset_args.k}_{model_args.n_layers}layers_{model_args.n_recurrences}recur"
    
    print(f"Running with configuration from: {args.config}")
    print(f"Model: {model_args.n_layers} layers, {model_args.n_heads} heads, {model_args.d_model} d_model")
    print(f"Dataset: {dataset_args.group}, k={dataset_args.k}, samples={dataset_args.max_samples}")
    print(f"Training: {training_args.epochs} epochs, lr={training_args.lr}, batch_size={training_args.batch_size}")
    
    if training_args.logging:
        print(f"WandB logging enabled. Project: {training_args.project_name}")

    # Start training
    train_with_config(model_args, dataset_args, training_args)

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Train state tracking models with YAML configuration.")
    
    # Config file
    parser.add_argument('--config', type=str, required=True, 
                       help='Path to the configuration YAML file.')
    
    # Overridable dataset arguments
    parser.add_argument('--group', type=str, help='Group type (e.g., Z3, S3).')
    parser.add_argument('--k', type=int, help='Sequence length parameter.')
    parser.add_argument('--max-samples', type=int, help='Maximum number of samples.')
    parser.add_argument('--strict-len', action='store_true', help='Use strict length dataset.')
    parser.add_argument('--train-size', type=float, help='Training split ratio.')
    
    # Overridable model arguments
    parser.add_argument('--d-model', type=int, help='Model dimension.')
    parser.add_argument('--n-heads', type=int, help='Number of attention heads.')
    parser.add_argument('--n-layers', type=int, help='Number of layers.')
    parser.add_argument('--n-recurrences', type=int, help='Number of recurrences for looped model.')
    parser.add_argument('--loop-start-layer', type=int, help='Start layer for looping.')
    parser.add_argument('--loop-end-layer', type=int, help='End layer for looping.')
    
    # Overridable training arguments
    parser.add_argument('--epochs', type=int, help='Number of training epochs.')
    parser.add_argument('--batch-size', type=int, help='Batch size.')
    parser.add_argument('--lr', type=float, help='Learning rate.')
    parser.add_argument('--no-logging', action='store_true', help='Disable WandB logging.')
    parser.add_argument('--project-name', type=str, help='WandB project name.')
    parser.add_argument('--run-name', type=str, help='WandB run name.')
    
    args = parser.parse_args()
    
    # Handle no-logging flag
    if args.no_logging:
        args.logging = False
    
    main(args)
