#!/usr/bin/env python3
"""
Main training dispatcher for all tasks in the project.
"""
import argparse
import os
import subprocess
import sys
from pathlib import Path


def get_available_tasks():
    """Get list of available tasks by scanning the tasks directory."""
    tasks_dir = Path(__file__).parent / "tasks"
    available_tasks = []
    
    if tasks_dir.exists():
        for task_dir in tasks_dir.iterdir():
            if task_dir.is_dir() and (task_dir / "run.py").exists():
                available_tasks.append(task_dir.name)
    
    return available_tasks


def run_task(task_name, config_path, additional_args):
    """Run a specific task."""
    task_dir = Path(__file__).parent / "tasks" / task_name
    run_script = task_dir / "run.py"
    
    if not run_script.exists():
        raise FileNotFoundError(f"Task run script not found: {run_script}")
    
    # Convert config path to absolute path
    abs_config_path = str(Path(config_path).resolve())
    
    # Build command
    cmd = [sys.executable, str(run_script), "--config", abs_config_path] + additional_args
    
    print(f"Running {task_name}: {' '.join(cmd)}")
    
    # Change to task directory and run
    original_cwd = os.getcwd()
    try:
        os.chdir(task_dir)
        result = subprocess.run(cmd, check=True)
        return result.returncode
    finally:
        os.chdir(original_cwd)


def run_assembly_task(config_path, additional_args):
    """Run the assembly-registers-task."""
    return run_task("assembly-registers-task", config_path, additional_args)


def run_state_tracking_task(config_path, additional_args):
    """Run the state-tracking-task."""
    return run_task("state-tracking-task", config_path, additional_args)


def main():
    parser = argparse.ArgumentParser(
        description="Training dispatcher for looped transformer experiments",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Train assembly task with specific config
  python train.py --task assembly-registers-task --config tasks/assembly-registers-task/configs/arithmetic_copy_load_8.yaml
  
  # Train state tracking task with looped model
  python train.py --task state-tracking-task --config tasks/state-tracking-task/configs/looped_example.yaml
  
  # Train with additional arguments
  python train.py --task assembly-registers-task --config tasks/assembly-registers-task/configs/base.yaml --use-wandb
        """
    )
    
    # Get available tasks
    available_tasks = get_available_tasks()
    
    parser.add_argument(
        "--task",
        type=str,
        required=True,
        choices=available_tasks,
        help=f"Task to train. Available tasks: {', '.join(available_tasks)}"
    )
    
    parser.add_argument(
        "--config",
        type=str,
        required=True,
        help="Path to the configuration file for the task"
    )
    
    # Parse known args to allow passing additional arguments to the task
    args, unknown_args = parser.parse_known_args()
    
    # Validate config path exists
    config_path = Path(args.config)
    if not config_path.exists():
        print(f"Error: Configuration file not found: {config_path}")
        return 1
    
    # Dispatch to appropriate task
    try:
        if args.task == "assembly-registers-task":
            return run_assembly_task(str(config_path), unknown_args)
        elif args.task == "state-tracking-task":
            return run_state_tracking_task(str(config_path), unknown_args)
        else:
            print(f"Error: Task '{args.task}' is not yet implemented in the dispatcher")
            return 1
            
    except subprocess.CalledProcessError as e:
        print(f"Error: Task execution failed with return code {e.returncode}")
        return e.returncode
    except Exception as e:
        print(f"Error: {e}")
        return 1


if __name__ == "__main__":
    sys.exit(main())