import argparse

import torch

from src.ut_train import train
from src.configs import ModelArgs, TrainingArgs

if __name__ == '__main__':
    # example command python run.py --config="arithmetic_copy_load_16"
    # TODO: command python run.py fails with key error 'quick_test'

    num_samples = 10 ** 6

    data_configs = {
        'arithmetic_copy_load_8': {"num_registers": 4, "modulus": 16, "max_program_len": 8, "max_exec_steps": 20, "num_samples": num_samples, "max_loops": 0, "max_nesting_depth": 0, "mode":
                                   "direct_to_final", "include_initial_state": True, "enable_add_sub": True, "enable_cp": True, "enable_load": True, "enable_loops": False, "seed": 42},
        'arithmetic_copy_load_16': {"num_registers": 4, "modulus": 16, "max_program_len": 64, "max_exec_steps": 20, "num_samples": num_samples, "max_loops": 0, "max_nesting_depth": 0, "mode":
                                    "direct_to_final", "include_initial_state": True, "enable_add_sub": True, "enable_cp": True, "enable_load": True, "enable_loops": False, "seed": 42},
        'arithmetic_copy_load_64': {"num_registers": 4, "modulus": 16, "max_program_len": 64, "max_exec_steps": 512, "num_samples": num_samples, "max_loops": 0, "max_nesting_depth": 0, "mode":
                                    "direct_to_final", "include_initial_state": True, "enable_add_sub": True, "enable_cp": True, "enable_load": True, "enable_loops": False, "seed": 42},
        'arithmetic_copy_load_128': {"num_registers": 4, "modulus": 16, "max_program_len": 128, "max_exec_steps": 512, "num_samples": num_samples, "max_loops": 0, "max_nesting_depth": 0, "mode":
                                     "direct_to_final", "include_initial_state": True, "enable_add_sub": True, "enable_cp": True, "enable_load": True, "enable_loops": False, "seed": 42},
        'eight_step': {"num_registers": 4, "modulus": 7, "max_program_len": 8, "max_exec_steps": 8, "num_samples": num_samples, "max_loops": 0, "max_nesting_depth": 0, "mode": "state_by_state",
                       "include_initial_state": True, "enable_add_sub": True, "enable_cp": True, "enable_load": False, "enable_loops": False, "seed": 42},
        'eight_step_6_layers': {"num_registers": 4, "modulus": 7, "max_program_len": 8, "max_exec_steps": 8, "num_samples": num_samples, "max_loops": 0, "max_nesting_depth": 0, "mode":
                                "state_by_state", "include_initial_state": True, "enable_add_sub": True, "enable_cp": True, "enable_load": False, "enable_loops": False, "seed": 42},

        'sixteen_step_4_layers': {"num_registers": 4, "modulus": 7, "max_program_len": 16, "max_exec_steps": 16, "num_samples": num_samples, "max_loops": 0, "max_nesting_depth": 0, "mode":
                                  "state_by_state", "include_initial_state": True, "enable_add_sub": True, "enable_cp": True, "enable_load": False, "enable_loops": False, "seed": 42},
        'sixteen_step_8_layers': {"num_registers": 4, "modulus": 7, "max_program_len": 16, "max_exec_steps": 16, "num_samples": num_samples, "max_loops": 0, "max_nesting_depth": 0, "mode":
                                  "state_by_state", "include_initial_state": True, "enable_add_sub": True, "enable_cp": True, "enable_load": False, "enable_loops": False, "seed": 42},
        'sixteen_step_12_layers': {"num_registers": 4, "modulus": 7, "max_program_len": 16, "max_exec_steps": 16, "num_samples": num_samples, "max_loops": 0, "max_nesting_depth": 0, "mode": "state_by_state",
                         "include_initial_state": True, "enable_add_sub": True, "enable_cp": True, "enable_load": False, "enable_loops": False, "seed": 42},
        'sixteen_step_16_layers': {"num_registers": 4, "modulus": 7, "max_program_len": 16, "max_exec_steps": 16, "num_samples": num_samples, "max_loops": 0, "max_nesting_depth": 0, "mode":
                                   "state_by_state", "include_initial_state": True, "enable_add_sub": True, "enable_cp": True, "enable_load": False, "enable_loops": False, "seed": 42},
        'sixteen_step_24_layers': {"num_registers": 4, "modulus": 7, "max_program_len": 16, "max_exec_steps": 16, "num_samples": num_samples, "max_loops": 0, "max_nesting_depth": 0, "mode":
                                   "state_by_state", "include_initial_state": True, "enable_add_sub": True, "enable_cp": True, "enable_load": False, "enable_loops": False, "seed": 42},

        'sixteen_direct_4_layers': {"num_registers": 4, "modulus": 7, "max_program_len": 16, "max_exec_steps": 16, "num_samples": num_samples, "max_loops": 0, "max_nesting_depth": 0, "mode":
                                    "direct_to_final", "include_initial_state": True, "enable_add_sub": True, "enable_cp": True, "enable_load": False, "enable_loops": False, "seed": 42},
        'sixteen_direct_8_layers': {"num_registers": 4, "modulus": 7, "max_program_len": 16, "max_exec_steps": 16, "num_samples": num_samples, "max_loops": 0, "max_nesting_depth": 0, "mode":
                                    "direct_to_final", "include_initial_state": True, "enable_add_sub": True, "enable_cp": True, "enable_load": False, "enable_loops": False, "seed": 42},
        'sixteen_direct_12_layers': {"num_registers": 4, "modulus": 7, "max_program_len": 16, "max_exec_steps": 16, "num_samples": num_samples, "max_loops": 0, "max_nesting_depth": 0, "mode":
                                     "direct_to_final", "include_initial_state": True, "enable_add_sub": True, "enable_cp": True, "enable_load": False, "enable_loops": False, "seed": 42},
        'sixteen_direct_16_layers': {"num_registers": 4, "modulus": 7, "max_program_len": 16, "max_exec_steps": 16, "num_samples": num_samples, "max_loops": 0, "max_nesting_depth": 0, "mode":
                                     "direct_to_final", "include_initial_state": True, "enable_add_sub": True, "enable_cp": True, "enable_load": False, "enable_loops": False, "seed": 42},
        'sixteen_direct_24_layers': {"num_registers": 4, "modulus": 7, "max_program_len": 16, "max_exec_steps": 16, "num_samples": num_samples, "max_loops": 0, "max_nesting_depth": 0, "mode":
                                   "direct_to_final", "include_initial_state": True, "enable_add_sub": True, "enable_cp": True, "enable_load": False, "enable_loops": False, "seed": 42},
    }

    parser = argparse.ArgumentParser(description="Train a GPT model on a synthetic assembly language.")
    parser.add_argument('--config', type=str, default='quick_test', choices=list(data_configs.keys()), 
                       help='Which configuration to run.')
    parser.add_argument('--use-wandb', action='store_true', help='Enable Weights & Biases logging.')
    parser.add_argument('--wandb-project', type=str, default='assembly-gpt', help='WandB project name.')
    parser.add_argument('--wandb-entity', type=str, default=None, help='WandB entity/username.')
    parser.add_argument('--wandb-run-name', type=str, default=None, help='WandB run name.')
    parser.add_argument('--wandb-tags', nargs='*', default=[], help='WandB tags for the run.')
    parser.add_argument('--wandb-notes', type=str, default=None, help='WandB notes for the run.')
    parser.add_argument('--save-path', type=str, default=None, help='Path to save the trained model.')
    parser.add_argument('--device', type=str, default=None, help='Device to use (cuda, cpu, or specific GPU like cuda:0).')
    
    args = parser.parse_args()
    
    d_model = 768
    n_heads = 12
    n_layers = 4
    max_len = 512
    
    model_configs = {
        # 'quick_test': ModelArgs(d_model=d_model, n_heads=n_heads, n_layers=n_layers, max_len=max_len), # this didn't have a data config made for it in the previous refactor, please fix before use
        'arithmetic_copy_load_8': ModelArgs(d_model=d_model, n_heads=n_heads, n_layers=n_layers, max_len=max_len),
        'arithmetic_copy_load_16': ModelArgs(d_model=d_model, n_heads=n_heads, n_layers=n_layers, max_len=max_len),
        'arithmetic_copy_load_64': ModelArgs(d_model=d_model, n_heads=n_heads, n_layers=n_layers, max_len=max_len),
        'arithmetic_copy_load_128': ModelArgs(d_model=d_model, n_heads=n_heads, n_layers=n_layers, max_len=max_len),

        # 'loops': ModelArgs(d_model=d_model, n_heads=n_heads, n_layers=8, max_len=max_len), # this didn't have a data config made for it in the previous refactor, please fix before use
        'eight_step': ModelArgs(d_model=d_model, n_heads=n_heads, n_layers=n_layers, max_len=max_len),
        'eight_step_6_layers': ModelArgs(d_model=d_model, n_heads=n_heads, n_layers=6, max_len=128),

        'sixteen_step_4_layers': ModelArgs(d_model=d_model, n_heads=n_heads, n_layers=4, max_len=max_len),
        'sixteen_step_8_layers': ModelArgs(d_model=d_model, n_heads=n_heads, n_layers=8, max_len=max_len),
        'sixteen_step_12_layers': ModelArgs(d_model=d_model, n_heads=n_heads, n_layers=12, max_len=max_len),
        'sixteen_step_16_layers': ModelArgs(d_model=d_model, n_heads=n_heads, n_layers=16, max_len=max_len),
        'sixteen_step_24_layers': ModelArgs(d_model=d_model, n_heads=n_heads, n_layers=24, max_len=max_len),

        'sixteen_direct_4_layers': ModelArgs(d_model=d_model, n_heads=n_heads, n_layers=4, max_len=max_len),
        'sixteen_direct_8_layers': ModelArgs(d_model=d_model, n_heads=n_heads, n_layers=8, max_len=max_len),
        'sixteen_direct_12_layers': ModelArgs(d_model=d_model, n_heads=n_heads, n_layers=12, max_len=max_len),
        'sixteen_direct_16_layers': ModelArgs(d_model=d_model, n_heads=n_heads, n_layers=16, max_len=max_len),
        'sixteen_direct_24_layers': ModelArgs(d_model=d_model, n_heads=n_heads, n_layers=24, max_len=max_len),
    }

    assert sorted(model_configs.keys()) == sorted(data_configs.keys()), "Keys in the model configs and data configs don't match"

    print(f"Running with configuration: {args.config}")
    if args.use_wandb:
        print(f"WandB logging enabled. Project: {args.wandb_project}")
    
    # Check CUDA availability and print device info
    if torch.cuda.is_available():
        print(f"CUDA available: {torch.cuda.device_count()} GPU(s)")
        for i in range(torch.cuda.device_count()):
            print(f"  GPU {i}: {torch.cuda.get_device_name(i)}")
    else:
        print("CUDA not available, will use CPU")
    
    # Create training configuration using the TrainingArgs class
    training_config = TrainingArgs(
        batch_size = 4,
        use_wandb=args.use_wandb,
        wandb_project=args.wandb_project,
        wandb_entity=args.wandb_entity,
        wandb_run_name=args.wandb_run_name,
        wandb_tags=args.wandb_tags,
        wandb_notes=args.wandb_notes,
        save_path=args.save_path,
        device=args.device if args.device else ("cuda" if torch.cuda.is_available() else "cpu")
    )
    print(f"Using device: {training_config.device}")
    model, final_metrics, exp_dir = train(model_configs[args.config], data_configs[args.config], training_config)
    print(final_metrics)
    
"""
    model, final_metrics, exp_dir = train(model_configs[args.config], data_configs[args.config], training_config)
    # code for running eval on pretrained model
    path_to_pretrained_model="/home/ext-jjunkin/data_snatha11/Experiments-for-Latent-Reasoning-And-Looped-Transformers/assembly-registers-task/experiments/20250724_093539_layers-12_heads-12_model-dim-768_seq-len-512/checkpoints/best_model.pth" # replace this with the global path to your own model 
    metrics = eval_wrapper(model_configs[args.config], data_configs[args.config], training_config, path_to_pretrained_model)
    print(metrics)
    
    # running training on new model
    model, final_metrics, exp_dir = train(model_configs[args.config], data_configs[args.config], training_config)
"""