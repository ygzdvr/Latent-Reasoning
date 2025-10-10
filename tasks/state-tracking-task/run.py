"""Main entry point for training state tracking models."""

import argparse
import yaml
import os
import sys
from datetime import datetime

import torch

# Add root directory to sys.path for absolute imports
# This assumes the script is run from its location in the project structure
sys.path.append(os.path.join(os.path.dirname(__file__), '..', '..'))

from src.train import train_with_config
from src.configs import ModelArgs
# Assuming DatasetArgs and TrainingArgs are defined elsewhere, e.g., in src.configs
# If not, they would need to be defined or imported. For now, we'll assume they exist.
from src.configs import DatasetArgs, TrainingArgs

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
    
    # Define which arguments belong to which config
    # This helps correctly override YAML settings with command-line arguments
    dataset_keys = {'group', 'k', 'strict_len', 'train_size', 'tagging', 'max_samples', 'supervised'}
    model_keys = {
        'd_model', 'n_heads', 'n_layers', 'dropout_rate', 'rope_base', 'max_len', 
        'loop_start_layer', 'loop_end_layer', 'adapter_init_identity',
        'block_type', 'norm_class_name', 'sampling_scheme', 'mean_recurrence',
        'mean_backprop_depth', 'injection_type', 'state_init', 'embed_step',
        'intermediate_noise_injection'
    }

    # Add command-line arguments to the configs
    for arg, value in vars(args).items():
        if value is not None and arg != 'config':
            # Don't override config with False values from store_true actions unless explicitly set
            if isinstance(value, bool) and not value and args.__getattribute__(arg) is False:
                continue
            
            # Check which config section the argument belongs to
            if arg in dataset_keys:
                dataset_config_dict[arg] = value
            elif arg in model_keys:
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
        recur_info = f"loop{model_args.mean_recurrence}-{model_args.mean_backprop_depth}" if model_args.model_type == "LoopedGPT" else ""
        training_args.run_name = f"{timestamp}_{dataset_args.group}_k{dataset_args.k}_{model_args.n_layers}L_{recur_info}"
    
    print(f"Running with configuration from: {args.config}")
    print(f"Model Args: {model_args}")
    print(f"Dataset Args: {dataset_args}")
    print(f"Training Args: {training_args}")
    
    if training_args.logging:
        print(f"WandB logging enabled. Project: {training_args.project_name}, Run: {training_args.run_name}")

    # Start training
    train_with_config(model_args, dataset_args, training_args)

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Train state tracking models with YAML configuration.")
    
    # Config file
    parser.add_argument('--config', type=str, required=True, 
                       help='Path to the configuration YAML file.')
    
    # --- Overridable dataset arguments ---
    parser.add_argument('--group', type=str, help='Group type (e.g., Z3, S3).')
    parser.add_argument('--k', type=int, help='Sequence length parameter.')
    parser.add_argument('--max-samples', type=int, help='Maximum number of samples.')
    parser.add_argument('--strict-len', action=argparse.BooleanOptionalAction, help='Use strict length dataset.')
    parser.add_argument('--train-size', type=float, help='Training split ratio.')
    
    # --- Overridable model arguments ---
    parser.add_argument('--d-model', type=int, help='Model dimension.')
    parser.add_argument('--n-heads', type=int, help='Number of attention heads.')
    parser.add_argument('--n-layers', type=int, help='Number of layers.')
    parser.add_argument('--loop-start-layer', type=int, help='Start layer for looping.')
    parser.add_argument('--loop-end-layer', type=int, help='End layer for looping.')
    parser.add_argument('--block-type', type=str, help='Type of transformer block (pre-norm, post-norm, sandwich).')
    parser.add_argument('--norm-class-name', type=str, help='Normalization layer to use (RMSNorm, LayerNorm).')
    parser.add_argument('--sampling-scheme', type=str, help='Recurrence sampling scheme.')
    parser.add_argument('--mean-recurrence', type=int, help='Mean number of total recurrent steps.')
    parser.add_argument('--mean-backprop-depth', type=int, help='Mean number of backprop steps in recurrence.')
    parser.add_argument('--injection-type', type=str, help='State injection type (add, linear).')
    parser.add_argument('--state-init', type=str, help='Initial state for recurrence (static, zero, normal).')
    parser.add_argument('--embed-step', action=argparse.BooleanOptionalAction, help='Enable timestep embedding.')
    parser.add_argument('--intermediate-noise-injection', type=float, help='Amount of noise to inject in recurrence.')
    
    # --- Overridable training arguments ---
    parser.add_argument('--epochs', type=int, help='Number of training epochs.')
    parser.add_argument('--batch-size', type=int, help='Batch size.')
    parser.add_argument('--lr', type=float, help='Learning rate.')
    parser.add_argument('--logging', action=argparse.BooleanOptionalAction, default=True, help='Enable/disable WandB logging.')
    parser.add_argument('--project-name', type=str, help='WandB project name.')
    parser.add_argument('--run-name', type=str, help='WandB run name.')
    
    args = parser.parse_args()
    
    main(args)
