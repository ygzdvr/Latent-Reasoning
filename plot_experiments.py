#!/usr/bin/env python3

import json
import os
import glob
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path
from collections import defaultdict

# Color schema - edit here to change experiment colors
COLOR_SCHEME = plt.cm.Set1

def load_experiment_data(experiment_dirs):
    """Load metrics data from experiment directories."""
    experiments = {}
    
    for exp_dir in experiment_dirs:
        exp_path = Path(exp_dir)
        if not exp_path.exists():
            print(f"Warning: Experiment directory {exp_dir} does not exist")
            continue
            
        # Extract experiment name from directory
        exp_name = exp_path.name
        
        # Find epoch metrics files (validation data)
        epoch_files = sorted(glob.glob(os.path.join(exp_dir, "logs", "metrics_epoch_*.json")))
        # Find step metrics files (training data)
        step_files = sorted(glob.glob(os.path.join(exp_dir, "logs", "metrics_step_*.json")))
        
        if not epoch_files and not step_files:
            print(f"Warning: No metrics files found in {exp_dir}")
            continue
            
        # Load epoch data (validation)
        epochs = []
        epoch_metrics = defaultdict(list)
        
        for metrics_file in epoch_files:
            try:
                with open(metrics_file, 'r') as f:
                    data = json.load(f)
                    
                epochs.append(data['epoch'])
                
                # Collect all metrics
                for key, value in data.items():
                    if key not in ['epoch', 'iteration', 'global_step']:
                        epoch_metrics[key].append(value)
                        
            except Exception as e:
                print(f"Error loading {metrics_file}: {e}")
                continue
        
        # Load step data (training)
        steps = []
        step_metrics = defaultdict(list)
        
        for metrics_file in step_files:
            try:
                with open(metrics_file, 'r') as f:
                    data = json.load(f)
                    
                steps.append(data.get('global_step', data.get('step', 0)))
                
                # Collect all metrics
                for key, value in data.items():
                    if key not in ['epoch', 'iteration', 'global_step', 'step']:
                        step_metrics[key].append(value)
                        
            except Exception as e:
                print(f"Error loading {metrics_file}: {e}")
                continue
        
        if epochs or steps:
            experiments[exp_name] = {
                'epochs': epochs,
                'epoch_metrics': dict(epoch_metrics),
                'steps': steps,
                'step_metrics': dict(step_metrics)
            }
    
    return experiments

def sample_data_5_percent(x_values, y_values):
    """Sample 5% of data points evenly distributed across the range."""
    if len(x_values) <= 5:
        return x_values, y_values
    
    # Calculate indices for 5% sampling (minimum 5 points)
    n_points = max(5, len(x_values) // 5)
    indices = np.linspace(0, len(x_values) - 1, n_points, dtype=int)
    
    return [x_values[i] for i in indices], [y_values[i] for i in indices]

def sample_data_50_percent(x_values, y_values):
    """Sample 50% of data points evenly distributed across the range."""
    if len(x_values) <= 50:
        return x_values, y_values
    
    # Calculate indices for 50% sampling (minimum 50 points)
    n_points = max(50, len(x_values) // 50)
    indices = np.linspace(0, len(x_values) - 1, n_points, dtype=int)
    
    return [x_values[i] for i in indices], [y_values[i] for i in indices]

def plot_experiments(experiment_dirs, save_path=None):
    """Plot experiments in a 3x2 grid."""
    
    # Load data
    experiments = load_experiment_data(experiment_dirs)
    
    if not experiments:
        print("No experiment data found!")
        return
    
    # Define the metrics to plot - top row (validation) and bottom row (training)
    val_metrics = [
        'val/loss',
        'val/sequence_accuracy', 
        'val/token_accuracy'
    ]
    
    train_metrics = [
        'train/loss',
        'train/sequence_accuracy',
        'train/token_accuracy'
    ]
    
    # Create 3x2 subplot grid with wider figure
    fig, axes = plt.subplots(2, 3, figsize=(24, 10))
    fig.suptitle('Experiment Metrics Comparison', fontsize=16)
    plt.subplots_adjust(wspace=0.2, hspace=0.3)
    
    # Define colors for different experiments
    colors = COLOR_SCHEME(np.linspace(0, 1, len(experiments)))
    
    # Plot validation metrics (top row) from epoch data
    for col, metric in enumerate(val_metrics):
        ax = axes[0, col]
        
        # Plot each experiment
        for exp_idx, (exp_name, exp_data) in enumerate(experiments.items()):
            if metric in exp_data['epoch_metrics'] and exp_data['epochs']:
                epochs = exp_data['epochs']
                values = exp_data['epoch_metrics'][metric]
                
                # Handle any None values
                valid_indices = [i for i, v in enumerate(values) if v is not None]
                if valid_indices:
                    valid_epochs = [epochs[i] for i in valid_indices]
                    valid_values = [values[i] for i in valid_indices]
                    
                    # Sample 10% of the data for sequence accuracy to reduce clutter
                    if 'sequence_accuracy' in metric:
                        valid_epochs, valid_values = sample_data_50_percent(valid_epochs, valid_values)
                    
                    ax.plot(valid_epochs, valid_values, 
                           color=colors[exp_idx], 
                           label=exp_name, 
                           marker='o', 
                           markersize=3,
                           linestyle='none')
        
        ax.set_title(metric.replace('/', ' ').title())
        ax.set_xlabel('Epoch')
        ax.set_ylabel('Value')
        ax.grid(True, alpha=0.3)
        
        # Add legend only to the rightmost subplot
        if col == 2:
            ax.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    
    # Plot training metrics (bottom row) from step data
    for col, metric in enumerate(train_metrics):
        ax = axes[1, col]
        
        # Plot each experiment
        for exp_idx, (exp_name, exp_data) in enumerate(experiments.items()):
            if metric in exp_data['step_metrics'] and exp_data['steps']:
                steps = exp_data['steps']
                values = exp_data['step_metrics'][metric]
                
                # Handle any None values
                valid_indices = [i for i, v in enumerate(values) if v is not None]
                if valid_indices:
                    valid_steps = [steps[i] for i in valid_indices]
                    valid_values = [values[i] for i in valid_indices]
                    
                    # Sample 10% of the data for sequence accuracy to reduce clutter
                    if 'sequence_accuracy' in metric:
                        valid_steps, valid_values = sample_data_5_percent(valid_steps, valid_values)
                    
                    ax.plot(valid_steps, valid_values, 
                           color=colors[exp_idx], 
                           label=exp_name, 
                           marker='o', 
                           markersize=3,
                           linestyle='none')
        
        ax.set_title(metric.replace('/', ' ').title())
        ax.set_xlabel('Step')
        ax.set_ylabel('Value')
        ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Plot saved to {save_path}")
    else:
        plt.show()

def main():
    """Main function to run the plotting script."""
    
    # Example usage - replace these with your actual experiment directories
    experiment_dirs = [
        "tasks/state-tracking-task/experiments/A5_121_state_tracking_k10_1loop_20251002_053803",
        "tasks/state-tracking-task/experiments/A5_121_state_tracking_k10_2loops_20251002_053801",
        "tasks/state-tracking-task/experiments/A5_121_state_tracking_k10_3loops_20251002_053801",
        "tasks/state-tracking-task/experiments/A5_121_state_tracking_k10_4loops_20251002_053828",
        "tasks/state-tracking-task/experiments/A5_121_state_tracking_k10_5loops_20251002_053828"
    ]
    
    # Filter to only existing directories
    existing_dirs = []
    for exp_dir in experiment_dirs:
        if os.path.exists(exp_dir):
            existing_dirs.append(exp_dir)
        else:
            print(f"Directory not found: {exp_dir}")
    
    if not existing_dirs:
        print("No valid experiment directories found!")
        print("Available experiments:")
        # List available experiments
        base_path = "tasks/state-tracking-task/experiments"
        if os.path.exists(base_path):
            for exp in os.listdir(base_path):
                exp_path = os.path.join(base_path, exp)
                if os.path.isdir(exp_path):
                    print(f"  {exp_path}")
        return
    
    print(f"Plotting {len(existing_dirs)} experiments:")
    for exp_dir in existing_dirs:
        print(f"  {exp_dir}")
    
    # Plot the experiments
    plot_experiments(existing_dirs, save_path="experiment_comparison.png")

if __name__ == "__main__":
    main()