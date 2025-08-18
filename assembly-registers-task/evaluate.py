import argparse
import json
import os
import torch
from datetime import datetime
from typing import List, Dict, Any, Tuple

try:
    import matplotlib.pyplot as plt
except ImportError:
    print("Warning: Matplotlib not found. Please run 'pip install matplotlib' to enable plot generation.")
    plt = None

from src.configs import ModelArgs, DatasetArgs, TrainingArgs
from src.train import eval_wrapper

def generate_report(
    output_dir: str,
    exp_name: str,
    results: List[Tuple[int, Dict[str, Any]]],
    original_train_len: int,
    include_plots: bool
):
    """Writes the evaluation results to a Markdown file."""
    report_filename = f"{exp_name}_eval_report.md"
    report_path = os.path.join(output_dir, report_filename)

    with open(report_path, "w") as f:
        f.write(f"# Evaluation Report: Generalization to Longer Sequences\n\n")
        f.write(f"**Experiment:** `{exp_name}`\n")
        f.write(f"**Evaluation Time:** `{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}`\n")
        f.write(f"**Model trained on max_program_len:** `{original_train_len}`\n\n")
        f.write("## Performance Metrics\n\n")
        headers = ["Max Program Length"] + [key.replace('val_', '') for key in results[0][1].keys()]
        f.write("| " + " | ".join(headers) + " |\n")
        f.write("|" + "---|" * len(headers) + "\n")

        for length, metrics in results:
            row_data = [f"{length}"] + [f"{value:.4f}" for value in metrics.values()]
            f.write("| " + " | ".join(row_data) + " |\n")

        if include_plots and plt:
            f.write("\n## Performance Plots\n\n")
            f.write("### Token Accuracy\n")
            f.write(f"![Token Accuracy Plot]({exp_name}_token_accuracy.png)\n\n")
            f.write("### Sequence Accuracy\n")
            f.write(f"![Sequence Accuracy Plot]({exp_name}_sequence_accuracy.png)\n")

    print(f"\n Successfully wrote evaluation report to: {report_path}")

def generate_plots(
    output_dir: str,
    exp_name: str,
    results: List[Tuple[int, Dict[str, Any]]],
    original_train_len: int
):
    """Generates and saves performance plots."""
    if not plt:
        print("Could not generate plots because matplotlib is not installed.")
        return

    lengths = [r[0] for r in results]
    token_accuracies = [r[1]['val_token_accuracy'] for r in results]
    sequence_accuracies = [r[1]['val_sequence_accuracy'] for r in results]

    plt.figure(figsize=(10, 6))
    plt.plot(lengths, token_accuracies, marker='o', linestyle='-', color='b')
    plt.title(f'Token Accuracy vs. Program Length\n(Exp: {exp_name})')
    plt.suptitle(f'Model Trained on Length {original_train_len}', fontsize=10)
    plt.xlabel('Max Program Length')
    plt.ylabel('Token Accuracy')
    plt.grid(True, which='both', linestyle='--', linewidth=0.5)
    plt.ylim(bottom=0)
    token_plot_path = os.path.join(output_dir, f"{exp_name}_token_accuracy.png")
    plt.savefig(token_plot_path)
    plt.close()

    plt.figure(figsize=(10, 6))
    plt.plot(lengths, sequence_accuracies, marker='s', linestyle='--', color='r')
    plt.title(f'Sequence Accuracy vs. Program Length\n(Exp: {exp_name})')
    plt.suptitle(f'Model Trained on Length {original_train_len}', fontsize=10)
    plt.xlabel('Max Program Length')
    plt.ylabel('Sequence Accuracy')
    plt.grid(True, which='both', linestyle='--', linewidth=0.5)
    plt.ylim(bottom=0)
    seq_plot_path = os.path.join(output_dir, f"{exp_name}_sequence_accuracy.png")
    plt.savefig(seq_plot_path)
    plt.close()

    print(f"Plots saved to: {output_dir}")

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
            print(f"Error: No model found in {checkpoint_dir}")
            return
    print(f"Found model: {model_path}")

    try:
        with open(os.path.join(config_dir, "model_config.json"), 'r') as f:
            model_cfg_dict = json.load(f)
        with open(os.path.join(config_dir, "train_config.json"), 'r') as f:
            train_cfg_dict = json.load(f)
        with open(os.path.join(config_dir, "data_config.json"), 'r') as f:
            base_data_cfg_dict = json.load(f)
    except FileNotFoundError as e:
        print(f"Error loading config file: {e}")
        return

    print("--- Loaded original configurations ---")
    original_train_len = base_data_cfg_dict.get('max_program_len', 'N/A')
    
    all_results = []
    for length in sorted(args.program_lengths):
        print(f"\n{'='*50}\nEVALUATING FOR MAX PROGRAM LENGTH: {length}\n{'='*50}")

        eval_data_cfg_dict = base_data_cfg_dict.copy()
        eval_data_cfg_dict['max_program_len'] = length
        eval_data_cfg_dict['num_samples'] = args.num_eval_samples
        
        # --- Add the fixed_length=True flag ---
        eval_data_cfg_dict['fixed_length'] = True
        
        if length > original_train_len:
            eval_data_cfg_dict['max_exec_steps'] = base_data_cfg_dict.get('max_exec_steps', 20) * (length // original_train_len * 2)

        # Add a check for fixed_length in DatasetArgs if it doesn't exist, to avoid errors
        if 'fixed_length' not in DatasetArgs.__annotations__:
            DatasetArgs.__annotations__['fixed_length'] = bool

        model_args = ModelArgs(**model_cfg_dict)
        training_args = TrainingArgs(**train_cfg_dict)
        dataset_args = DatasetArgs(**eval_data_cfg_dict)
        
        training_args.device = "cuda" if torch.cuda.is_available() else "cpu"
        
        metrics = eval_wrapper(model_args, dataset_args, training_args, model_path)
        all_results.append((length, metrics))

    output_dir = args.output_dir if args.output_dir else args.experiment_dir
    os.makedirs(output_dir, exist_ok=True)

    if args.generate_plots:
        generate_plots(output_dir, exp_name, all_results, original_train_len)
    
    if args.generate_report:
        generate_report(output_dir, exp_name, all_results, original_train_len, args.generate_plots)

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Evaluate a model and generate reports/plots.")
    parser.add_argument('--experiment-dir', type=str, required=True, help="Path to the experiment's root directory.")
    parser.add_argument('--program-lengths', nargs='+', type=int, default=[16, 18, 24, 30, 36, 72], help="List of program lengths to evaluate.")
    parser.add_argument('--num-eval-samples', type=int, default=10000, help="Number of data points for each evaluation run.")
    parser.add_argument('--generate-report', action='store_true', help="Generate a Markdown report of the results.")
    parser.add_argument('--generate-plots', action='store_true', help="Generate PNG plots of the results.")
    parser.add_argument('--output-dir', type=str, default=None, help="Directory to save reports and plots. Defaults to the experiment directory.")
    
    args = parser.parse_args()
    main(args)
