import argparse
import json
import os
import torch
from datetime import datetime
from typing import List, Dict, Any, Tuple

try:
    import matplotlib.pyplot as plt
    import matplotlib.cm as cm
    import numpy as np
except ImportError:
    print("Warning: Matplotlib/Numpy not found. Please run 'pip install matplotlib numpy' to enable plot generation.")
    plt = None

from src.configs import ModelArgs, DatasetArgs, TrainingArgs
from src.train import eval_wrapper

def generate_report(
    output_dir: str,
    exp_name: str,
    results_by_k: Dict[int, List[Tuple[int, Dict[str, Any]]]],
    original_train_len: int,
    original_k: int,
    include_plots: bool
):
    """Writes a comprehensive evaluation report for different k-values."""
    report_filename = f"{exp_name}_k_eval_report.md"
    report_path = os.path.join(output_dir, report_filename)

    with open(report_path, "w") as f:
        f.write(f"# Evaluation Report: Generalization with Varying Loops (k)\n\n")
        f.write(f"**Experiment:** `{exp_name}`\n")
        f.write(f"**Model trained on (max_program_len, k):** `({original_train_len}, {original_k})`\n\n")

        for k_value, results in results_by_k.items():
            f.write(f"## Results for k = {k_value}\n\n")
            headers = ["Max Program Length"] + [key.replace('val_', '') for key in results[0][1].keys()]
            f.write("| " + " | ".join(headers) + " |\n")
            f.write("|" + "---|" * len(headers) + "\n")

            for length, metrics in results:
                row_data = [f"{length}"] + [f"{value:.4f}" for value in metrics.values()]
                f.write("| " + " | ".join(row_data) + " |\n")
            f.write("\n")

        if include_plots and plt:
            f.write("## Performance Plots\n\n")
            f.write("Plots compare the performance of different `k` values across program lengths.\n\n")
            f.write("### Token Accuracy\n")
            f.write(f"![Token Accuracy Plot]({exp_name}_token_accuracy_by_k.png)\n\n")
            f.write("### Sequence Accuracy\n")
            f.write(f"![Sequence Accuracy Plot]({exp_name}_sequence_accuracy_by_k.png)\n")

    print(f"\n📈 Successfully wrote evaluation report to: {report_path}")

def generate_plots(
    output_dir: str,
    exp_name: str,
    results_by_k: Dict[int, List[Tuple[int, Dict[str, Any]]]],
    original_train_len: int,
    original_k: int
):
    """Generates and saves performance plots comparing different k-values."""
    if not plt:
        print("Could not generate plots because matplotlib is not installed.")
        return

    k_values = sorted(results_by_k.keys())
    colors = cm.viridis(np.linspace(0, 1, len(k_values)))

    plt.figure(figsize=(12, 7))
    for i, k in enumerate(k_values):
        results = results_by_k[k]
        lengths = [r[0] for r in results]
        accuracies = [r[1]['val_token_accuracy'] for r in results]
        plt.plot(lengths, accuracies, marker='o', linestyle='-', color=colors[i], label=f'k = {k}')

    plt.title(f'Token Accuracy vs. Program Length for Different k\n(Exp: {exp_name})')
    plt.suptitle(f'Model Trained on Length {original_train_len} with k={original_k}', fontsize=10)
    plt.xlabel('Max Program Length')
    plt.ylabel('Token Accuracy')
    plt.legend()
    plt.grid(True, which='both', linestyle='--', linewidth=0.5)
    plt.ylim(bottom=0)
    plot_path = os.path.join(output_dir, f"{exp_name}_token_accuracy_by_k.png")
    plt.savefig(plot_path)
    plt.close()

    plt.figure(figsize=(12, 7))
    for i, k in enumerate(k_values):
        results = results_by_k[k]
        lengths = [r[0] for r in results]
        accuracies = [r[1]['val_sequence_accuracy'] for r in results]
        plt.plot(lengths, accuracies, marker='s', linestyle='--', color=colors[i], label=f'k = {k}')

    plt.title(f'Sequence Accuracy vs. Program Length for Different k\n(Exp: {exp_name})')
    plt.suptitle(f'Model Trained on Length {original_train_len} with k={original_k}', fontsize=10)
    plt.xlabel('Max Program Length')
    plt.ylabel('Sequence Accuracy')
    plt.legend()
    plt.grid(True, which='both', linestyle='--', linewidth=0.5)
    plt.ylim(bottom=0)
    plot_path = os.path.join(output_dir, f"{exp_name}_sequence_accuracy_by_k.png")
    plt.savefig(plot_path)
    plt.close()

    print(f" Plots saved to: {output_dir}")

def main(args):
    """Main evaluation function."""
    if not os.path.isdir(args.experiment_dir):
        print(f"Error: Experiment directory not found at: {args.experiment_dir}")
        return

    exp_name = os.path.basename(args.experiment_dir.strip('/\\'))
    config_dir = os.path.join(args.experiment_dir, "config")
    checkpoint_dir = os.path.join(args.experiment_dir, "checkpoints")

    model_path = os.path.join(checkpoint_dir, "best_model.pth")
    if not os.path.exists(model_path):
        model_path = os.path.join(checkpoint_dir, "latest_model.pth")
        if not os.path.exists(model_path):
            print(f"Error: No model found in {checkpoint_dir}"); return

    try:
        with open(os.path.join(config_dir, "model_config.json"), 'r') as f:
            model_cfg_dict = json.load(f)
        with open(os.path.join(config_dir, "train_config.json"), 'r') as f:
            train_cfg_dict = json.load(f)
        with open(os.path.join(config_dir, "data_config.json"), 'r') as f:
            base_data_cfg_dict = json.load(f)
    except FileNotFoundError as e:
        print(f"Error loading config file: {e}"); return

    original_train_len = model_cfg_dict.get('max_program_len', base_data_cfg_dict.get('max_program_len', 'N/A'))
    original_k = model_cfg_dict.get('k', 'N/A')
    
    k_values_to_test = args.k_values
    if model_cfg_dict.get('model_type') != 'LoopedGPT':
        if args.k_values:
            print("Warning: --k-values provided for a non-LoopedGPT model. This argument will be ignored.")
        k_values_to_test = [original_k] 
    elif not args.k_values:
        k_values_to_test = [original_k] 

    all_results_by_k = {}
    for k_val in k_values_to_test:
        all_results_by_k[k_val] = []
        print(f"\n{'#'*60}\n# EVALUATING WITH K = {k_val}\n{'#'*60}")
        
        for length in sorted(args.program_lengths):
            print(f"\n{'='*50}\nEVALUATING FOR MAX PROGRAM LENGTH: {length}\n{'='*50}")

            eval_model_cfg_dict = model_cfg_dict.copy()
            eval_data_cfg_dict = base_data_cfg_dict.copy()

            eval_data_cfg_dict['max_program_len'] = length
            eval_data_cfg_dict['num_samples'] = args.num_eval_samples
            eval_data_cfg_dict['fixed_length'] = True
            if model_cfg_dict.get('model_type') == 'LoopedGPT':
                eval_model_cfg_dict['k'] = k_val
            
            if length > original_train_len:
                eval_data_cfg_dict['max_exec_steps'] = base_data_cfg_dict.get('max_exec_steps', 20) * (length // original_train_len * 2)

            model_args = ModelArgs(**eval_model_cfg_dict)
            training_args = TrainingArgs(**train_cfg_dict)
            dataset_args = DatasetArgs(**eval_data_cfg_dict)
            
            training_args.device = "cuda" if torch.cuda.is_available() else "cpu"
            
            metrics = eval_wrapper(model_args, dataset_args, training_args, model_path)
            all_results_by_k[k_val].append((length, metrics))

    output_dir = args.output_dir if args.output_dir else args.experiment_dir
    os.makedirs(output_dir, exist_ok=True)

    if args.generate_plots:
        generate_plots(output_dir, exp_name, all_results_by_k, original_train_len, original_k)
    
    if args.generate_report:
        generate_report(output_dir, exp_name, all_results_by_k, original_train_len, original_k, args.generate_plots)

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Evaluate a LoopedGPT model with varying k-values and program lengths.")
    parser.add_argument('--experiment-dir', type=str, required=True, help="Path to the experiment's root directory.")
    parser.add_argument('--program-lengths', nargs='+', type=int, default=[16, 24, 32, 48, 64], help="List of program lengths to evaluate.")
    parser.add_argument('--num-eval-samples', type=int, default=1000, help="Number of data points for each evaluation run.")
    parser.add_argument('--k-values', nargs='+', type=int, default=None, help="List of k-values (loops) to evaluate for LoopedGPT models.")
    parser.add_argument('--generate-report', action='store_true', help="Generate a Markdown report of the results.")
    parser.add_argument('--generate-plots', action='store_true', help="Generate PNG plots of the results.")
    parser.add_argument('--output-dir', type=str, default=None, help="Directory to save reports/plots. Defaults to the experiment directory.")
    
    args = parser.parse_args()
    main(args)
