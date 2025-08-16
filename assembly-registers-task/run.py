import argparse
import yaml
import os
from datetime import datetime

import torch

from src.train import train
from src.configs import ModelArgs, DatasetArgs, TrainingArgs

def load_config(config_path):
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
    # Load configuration from YAML file
    config = load_config(args.config)

    # Extract configurations for model, dataset, and training
    model_config_dict = config.get('model', {})
    dataset_config_dict = config.get('dataset', {})
    training_config_dict = config.get('training', {})
    print(training_config_dict)
    # Add command-line arguments to the training config
    for arg, value in vars(args).items():
        if value is not None and arg != 'config':
            # Don't override config with False values from store_true actions
            if isinstance(value, bool) and not value:
                continue
            training_config_dict[arg] = value

    # Create dataclass instances
    model_args = ModelArgs(**model_config_dict)
    dataset_args = DatasetArgs(**dataset_config_dict)
    training_args = TrainingArgs(**training_config_dict)
    print(training_args)
    # Set up experiment name and directory
    if training_args.exp_name is None:
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        training_args.exp_name = f"{timestamp}_layers-{model_args.n_layers}_heads-{model_args.n_heads}_model-dim-{model_args.d_model}_seq-len-{model_args.max_len}"
    
    if training_args.save_path is None:
        training_args.save_path = os.path.join(training_args.base_exp_dir, training_args.exp_name)
    
    print(f"Running with configuration from: {args.config}")
    print(args.config)
    if training_args.use_wandb:
        print(f"WandB logging enabled. Project: {training_args.wandb_project}")
    
    # Check GPU availability and print device info
    if torch.cuda.is_available():
        print(f"CUDA available: {torch.cuda.device_count()} GPU(s)")
        training_args.device = "cuda"
        for i in range(torch.cuda.device_count()):
            print(f"  GPU {i}: {torch.cuda.get_device_name(i)}")
    elif torch.backends.mps.is_available():
        print("MPS available. Using MPS.")
        training_args.device = "mps"
    else:
        print("CUDA and MPS not available, will use CPU")
        training_args.device = "cpu"
    print(f"Using device: {training_args.device}")

    # Start training
    train(model_args, dataset_args, training_args)

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Train a GPT model on a synthetic assembly language.")
    
    # Config file
    parser.add_argument('--config', type=str, required=True, 
                       help='Path to the configuration YAML file.')
    
    # Overridable training arguments
    parser.add_argument('--use-wandb', action='store_true', help='Enable Weights & Biases logging.')
    parser.add_argument('--wandb-project', type=str, help='WandB project name.')
    parser.add_argument('--wandb-entity', type=str, help='WandB entity/username.')
    parser.add_argument('--wandb-run-name', type=str, help='WandB run name.')
    parser.add_argument('--wandb-tags', nargs='*', help='WandB tags for the run.')
    parser.add_argument('--wandb-notes', type=str, help='WandB notes for the run.')
    parser.add_argument('--save-path', type=str, help='Path to save the trained model.')
    parser.add_argument('--device', type=str, help='Device to use (cuda, cpu, or specific GPU like cuda:0).')
    
    args = parser.parse_args()
    main(args)
