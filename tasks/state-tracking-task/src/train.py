import logging
from functools import partial
from pathlib import Path
from pprint import pformat
from random import randint
from typing import Union, Optional
import json
import os
from datetime import datetime

import fire
import humanize
import torch
import torch.nn.functional as F
from accelerate import Accelerator
from accelerate.logging import get_logger
from accelerate.utils import set_seed
from dotenv import load_dotenv
import matplotlib.pyplot as plt
import numpy as np

from .utils import (
    ce_loss,
    reduce_metrics,
    sequence_accuracy,
    token_accuracy,
    pad_collate,
    compute_metrics,
    create_scheduler
)
from models.looped_model import LoopedGPT
from torch import optim
from torch.utils.data import DataLoader
from tqdm.auto import tqdm
import wandb

from .datagen import get_dataset
from .configs import ModelArgs, DatasetArgs, TrainingArgs

logging.basicConfig(
    format="%(asctime)s - %(levelname)s - %(name)s - %(message)s",
    datefmt="%Y-%d-%m %H:%M:%S",
    level=logging.INFO,
)
log = get_logger(__name__)

load_dotenv()

def create_training_plots(metrics_history, plots_dir):
    """Create and save training plots."""
    plots_dir = Path(plots_dir)
    plots_dir.mkdir(parents=True, exist_ok=True)

    # Extract epoch data if available, otherwise generate range
    epochs = metrics_history.get('epoch', [])
    if not epochs:
        # Fallback for older metric logs or if epoch isn't logged per validation
        num_val_points = len(metrics_history.get('val/loss', []))
        epochs = list(range(num_val_points))

    # Plot training and validation loss
    plt.figure(figsize=(10, 6))
    if 'train/loss' in metrics_history and metrics_history['train/loss']:
        # This assumes train/loss is a list of epoch averages
        plt.plot(epochs[:len(metrics_history['train/loss'])], metrics_history['train/loss'], 'b-', label='Training Loss', alpha=0.7)

    if 'val/loss' in metrics_history and metrics_history['val/loss']:
        plt.plot(epochs[:len(metrics_history['val/loss'])], metrics_history['val/loss'], 'r-o', label='Validation Loss', alpha=0.7)
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.title('Training and Validation Loss')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.savefig(plots_dir / 'loss_curves.png', dpi=300, bbox_inches='tight')
    plt.close()

    # Plot training and validation accuracy
    plt.figure(figsize=(10, 6))
    if 'train/sequence_accuracy' in metrics_history and metrics_history['train/sequence_accuracy']:
        plt.plot(epochs[:len(metrics_history['train/sequence_accuracy'])], metrics_history['train/sequence_accuracy'], 'b-', label='Training Accuracy', alpha=0.7)

    if 'val/sequence_accuracy' in metrics_history and metrics_history['val/sequence_accuracy']:
        plt.plot(epochs[:len(metrics_history['val/sequence_accuracy'])], metrics_history['val/sequence_accuracy'], 'r-o', label='Validation Accuracy', alpha=0.7)
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy')
    plt.title('Training and Validation Sequence Accuracy')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.savefig(plots_dir / 'accuracy_curves.png', dpi=300, bbox_inches='tight')
    plt.close()

    print(f"Plots saved to {plots_dir}")


def train_with_config(
    model_config: ModelArgs,
    dataset_config: DatasetArgs,
    training_config: TrainingArgs
):
    """Train looped GPT model using configuration dataclasses."""
    if training_config.seed is None:
        training_config.seed = randint(0, 2**32 - 1)

    set_seed(training_config.seed)

    # Create experiment directory for local saving
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    recur_info = f"loop{model_config.mean_recurrence}-{model_config.mean_backprop_depth}" if model_config.model_type == "LoopedGPT" else ""
    exp_name = training_config.exp_name or f"{dataset_config.group}_k{dataset_config.k}_{model_config.n_layers}L_{recur_info}"
    exp_dir = Path(__file__).parent.parent / "experiments" / f"{exp_name}_{timestamp}"
    exp_dir.mkdir(parents=True, exist_ok=True)

    # Create subdirectories
    (exp_dir / "checkpoints").mkdir(exist_ok=True)
    (exp_dir / "plots").mkdir(exist_ok=True)
    (exp_dir / "logs").mkdir(exist_ok=True)

    accelerator = Accelerator(log_with="wandb" if training_config.logging else None)

    if accelerator.is_main_process and training_config.logging:
        wandb_entity = os.getenv("WANDB_ENTITY", "assembly-gpt")
        wandb_project = os.getenv("WANDB_PROJECT", training_config.project_name or "default_project")

        accelerator.init_trackers(
            project_name=wandb_project,
            config={
                "model": vars(model_config),
                "dataset": vars(dataset_config),
                "training": vars(training_config),
            },
            init_kwargs={
                "wandb": {
                    "entity": wandb_entity,
                    "name": training_config.run_name,
                }
            }
        )
        print(f"🚀 WandB initialized! View your run at: {wandb.run.url}")
    elif accelerator.is_main_process:
        log.info("Weights & Biases logging is disabled. Set `logging=True` in TrainingArgs to enable.")

    log.setLevel(training_config.log_level)

    # Load dataset
    datadict = get_dataset(
        group=dataset_config.group,
        k=dataset_config.k,
        strict_len=dataset_config.strict_len,
        train_size=dataset_config.train_size,
        data_dir=dataset_config.data_dir,
        supervised=dataset_config.supervised,
        max_samples=dataset_config.max_samples,
    )
    dataset = datadict["dataset"]
    n_vocab = datadict["n_vocab"]
    tokenizer = datadict["tokenizer"]
    collate_fn = partial(pad_collate, pad_token_id=tokenizer.pad_token_id)

    # Update model config with vocab size
    model_config.vocab_size = n_vocab

    # Combine all configs for logging
    full_config_log = {
        **vars(model_config),
        **vars(dataset_config),
        **vars(training_config),
        "n_vocab": n_vocab,
        "experiment_dir": str(exp_dir),
        "timestamp": timestamp,
    }

    # Save configuration to experiment directory
    if accelerator.is_main_process:
        with open(exp_dir / "config.json", "w") as f:
            serializable_config = {k: str(v) if not isinstance(v, (int, float, str, bool, list, dict, type(None))) else v for k, v in full_config_log.items()}
            json.dump(serializable_config, f, indent=2)

    metrics_history = {
        "train/loss": [],
        "train/sequence_accuracy": [],
        "val/loss": [],
        "val/sequence_accuracy": [],
        "epoch": [],
    }

    log.info(f"Full Config: {pformat(full_config_log)}")
    log.info(f"Dataset: {dataset}")

    # Create model based on type
    if model_config.model_type == "LoopedGPT":
        model = LoopedGPT(model_config)
    else:
        from models.base_model import GPT
        model = GPT(model_config)

    if training_config.compile:
        log.info("Compiling model...")
        model = torch.compile(model)
        log.info("Model compiled!")

    num_params = sum(p.numel() for p in model.parameters())
    log.info(f"Model: {model_config.model_type}")
    log.info(
        f"Number of parameters: {humanize.intword(num_params)}"
        f" ({num_params})"
    )
    log.info(f"Accelerator state: {accelerator.state}")

    optimizer = optim.AdamW(
        model.parameters(),
        lr=training_config.lr,
        betas=(training_config.beta1, training_config.beta2),
        eps=training_config.op_eps,
        weight_decay=training_config.weight_decay,
    )

    if dataset_config.train_size < 1:
        train_dataloader = DataLoader(
            dataset["train"],
            shuffle=True,
            batch_size=training_config.batch_size,
            collate_fn=collate_fn,
        )
        eval_dataloader = DataLoader(
            dataset["test"],
            shuffle=False,
            batch_size=training_config.batch_size,
            collate_fn=collate_fn,
        )
    else:
        train_dataloader = DataLoader(
            dataset,
            shuffle=True,
            batch_size=training_config.batch_size,
            collate_fn=collate_fn,
        )
        eval_dataloader = DataLoader(
            dataset,
            shuffle=False,
            batch_size=training_config.batch_size,
            collate_fn=collate_fn,
        )

    steps_per_epoch = len(train_dataloader)
    total_steps = training_config.epochs * steps_per_epoch

    scheduler = create_scheduler(
        optimizer,
        scheduler_type=training_config.scheduler_type,
        warmup_steps=training_config.warmup_steps,
        total_steps=total_steps,
        min_lr_ratio=training_config.min_lr_ratio
    )

    model, optimizer, train_dataloader, eval_dataloader, scheduler = accelerator.prepare(
        model, optimizer, train_dataloader, eval_dataloader, scheduler
    )

    metric_fns = { "loss": ce_loss }
    if dataset_config.tagging:
        metric_fns["sequence_accuracy"] = sequence_accuracy
        metric_fns["token_accuracy"] = token_accuracy

    global_step = 0
    best_val_acc = 0.0

    for epoch in (n_bar := tqdm(range(training_config.epochs), desc="Epochs", position=0, disable=not accelerator.is_main_process)):
        model.train()
        epoch_train_losses = []
        epoch_train_accs = []
        for batch in (t_bar := tqdm(train_dataloader, desc="Train", position=1, leave=False, disable=not accelerator.is_main_process)):
            global_step += 1
            optimizer.zero_grad()

            source = batch["input_ids"]
            target = batch["labels"]

            logits, loss, num_iterations = model(source, targets=target)

            accelerator.backward(loss)

            if training_config.gradient_clip is not None:
                accelerator.clip_grad_norm_(model.parameters(), training_config.gradient_clip)

            optimizer.step()
            scheduler.step()

            t_bar.set_postfix({"loss": f"{loss.item():.5f}"})

            # Gather metrics across devices for epoch averaging
            loss_gathered = accelerator.gather(loss.repeat(training_config.batch_size))
            epoch_train_losses.extend(loss_gathered.detach().cpu().numpy())

            if dataset_config.tagging:
                predictions, references = accelerator.gather_for_metrics((logits, target))
                metrics = compute_metrics(
                    [(predictions, references)],
                    tokenizer=tokenizer,
                    metric_fns={"sequence_accuracy": sequence_accuracy},
                    prefix="train",
                )
                epoch_train_accs.append( metrics["train/sequence_accuracy"])

            if global_step % 50 == 0:
                log_metrics = {
                    "train/step_loss": loss.item(),
                    "train/learning_rate": optimizer.param_groups[0]['lr']
                }
                accelerator.log(log_metrics, step=global_step)

        # Log epoch-level training metrics
        avg_train_loss = np.mean(epoch_train_losses) if epoch_train_losses else 0
        avg_train_acc = np.mean(epoch_train_accs) if epoch_train_accs else 0
        epoch_train_metrics = {
            "train/loss": avg_train_loss,
            "train/sequence_accuracy": avg_train_acc
        }
        accelerator.log({"epoch": epoch, **epoch_train_metrics}, step=global_step)
        # FIX: Convert numpy types to native Python types for JSON serialization
        metrics_history["train/loss"].append(float(avg_train_loss))
        metrics_history["train/sequence_accuracy"].append(float(avg_train_acc))

        # --- Validation Loop ---
        model.eval()
        eval_results = []
        for batch in tqdm(eval_dataloader, desc="Eval", position=1, leave=False, disable=not accelerator.is_main_process):
            source = batch["input_ids"]
            target = batch["labels"]
            with torch.no_grad():
                logits, _, num_iterations = model(source, targets=target)

            predictions, references = accelerator.gather_for_metrics((logits, target))

            metrics = compute_metrics(
                [(predictions, references)],
                prefix="val",
                tokenizer=tokenizer,
                metric_fns=metric_fns,
            )
            eval_results.append(metrics)

        eval_metrics = reduce_metrics(eval_results)

        if eval_metrics.get("val/sequence_accuracy", 0) > best_val_acc:
            best_val_acc = eval_metrics["val/sequence_accuracy"]
            if accelerator.is_main_process:
                accelerator.save_state(exp_dir / "checkpoints" / "best_model")

        eval_metrics["val/best_sequence_accuracy"] = best_val_acc
        accelerator.log(eval_metrics, step=global_step)

        # FIX: Convert numpy types to native Python types for JSON serialization
        val_loss = eval_metrics.get("val/loss")
        val_acc = eval_metrics.get("val/sequence_accuracy")
        metrics_history["val/loss"].append(float(val_loss) if val_loss is not None else None)
        metrics_history["val/sequence_accuracy"].append(float(val_acc) if val_acc is not None else None)
        metrics_history["epoch"].append(epoch)

        n_bar.set_postfix({"val/acc": f"{eval_metrics.get('val/sequence_accuracy', 0):.3f}"})

        if training_config.max_val_acc is not None and best_val_acc >= training_config.max_val_acc:
            log.info(f"Validation accuracy reached {training_config.max_val_acc}. Stopping training.")
            break

    # --- End of Training ---
    if accelerator.is_main_process:
        log.info(f"Final evaluation metrics: {eval_metrics}")
        accelerator.save_state(exp_dir / "checkpoints" / "final_model")
        with open(exp_dir / "logs" / "metrics_history.json", "w") as f:
            json.dump(metrics_history, f, indent=2)
        create_training_plots(metrics_history, exp_dir / "plots")

    accelerator.end_training()
    log.info(f"Training completed. Results saved to: {exp_dir}")