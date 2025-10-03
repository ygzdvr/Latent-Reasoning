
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
# Replace sfirah imports with local utils
from .utils import (
    ce_loss,
    reduce_metrics,
    sequence_accuracy,
    token_accuracy,
)
# Commenting out sfirah model imports since we only use LoopedGPT
# from sfirah.mlp import MLPSequenceClassifier
# from sfirah.rnn import (
#     GRUSequenceClassifier,
#     GRUTokenClassifier,
#     LSTMSequenceClassifier,
#     LSTMTokenClassifier,
#     SRNSequenceClassifier,
#     SRNTokenClassifier,
# )
# from sfirah.s4 import S4TokenClassifier
# from sfirah.ids4 import IDS4TokenClassifier
# from sfirah.transformers import EncoderSequenceClassifier, EncoderTokenClassifier
from models.looped_model import LoopedGPT
from torch import optim
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from .datagen import get_dataset
from .utils import pad_collate, compute_metrics, create_scheduler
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
    
    # Plot training and validation loss
    if 'train_loss' in metrics_history and 'val_loss' in metrics_history:
        plt.figure(figsize=(10, 6))
        epochs = metrics_history.get('epochs', range(len(metrics_history['train_loss'])))
        if len(metrics_history['train_loss']) > 0:
            plt.plot(epochs[:len(metrics_history['train_loss'])], metrics_history['train_loss'], 'b-', label='Training Loss', alpha=0.7)
        if len(metrics_history['val_loss']) > 0:
            plt.plot(epochs[:len(metrics_history['val_loss'])], metrics_history['val_loss'], 'r-', label='Validation Loss', alpha=0.7)
        plt.xlabel('Epoch')
        plt.ylabel('Loss')
        plt.title('Training and Validation Loss')
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.savefig(plots_dir / 'loss_curves.png', dpi=300, bbox_inches='tight')
        plt.close()
    
    # Plot training and validation accuracy
    if 'train_sequence_accuracy' in metrics_history and 'val_sequence_accuracy' in metrics_history:
        plt.figure(figsize=(10, 6))
        epochs = metrics_history.get('epochs', range(len(metrics_history['train_sequence_accuracy'])))
        if len(metrics_history['train_sequence_accuracy']) > 0:
            plt.plot(epochs[:len(metrics_history['train_sequence_accuracy'])], metrics_history['train_sequence_accuracy'], 'b-', label='Training Accuracy', alpha=0.7)
        if len(metrics_history['val_sequence_accuracy']) > 0:
            plt.plot(epochs[:len(metrics_history['val_sequence_accuracy'])], metrics_history['val_sequence_accuracy'], 'r-', label='Validation Accuracy', alpha=0.7)
        plt.xlabel('Epoch')
        plt.ylabel('Accuracy')
        plt.title('Training and Validation Sequence Accuracy')
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.savefig(plots_dir / 'accuracy_curves.png', dpi=300, bbox_inches='tight')
        plt.close()
    
    # Plot token accuracy if available
    if 'train_token_accuracy' in metrics_history and 'val_token_accuracy' in metrics_history:
        plt.figure(figsize=(10, 6))
        epochs = metrics_history.get('epochs', range(len(metrics_history['train_token_accuracy'])))
        if len(metrics_history['train_token_accuracy']) > 0:
            plt.plot(epochs[:len(metrics_history['train_token_accuracy'])], metrics_history['train_token_accuracy'], 'b-', label='Training Token Accuracy', alpha=0.7)
        if len(metrics_history['val_token_accuracy']) > 0:
            plt.plot(epochs[:len(metrics_history['val_token_accuracy'])], metrics_history['val_token_accuracy'], 'r-', label='Validation Token Accuracy', alpha=0.7)
        plt.xlabel('Epoch')
        plt.ylabel('Token Accuracy')
        plt.title('Training and Validation Token Accuracy')
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.savefig(plots_dir / 'token_accuracy_curves.png', dpi=300, bbox_inches='tight')
        plt.close()
    
    # Create a summary plot with multiple metrics
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    
    # Loss subplot
    if 'train_loss' in metrics_history and 'val_loss' in metrics_history:
        epochs = metrics_history.get('epochs', range(len(metrics_history['train_loss'])))
        if len(metrics_history['train_loss']) > 0:
            axes[0, 0].plot(epochs[:len(metrics_history['train_loss'])], metrics_history['train_loss'], 'b-', label='Train', alpha=0.7)
        if len(metrics_history['val_loss']) > 0:
            axes[0, 0].plot(epochs[:len(metrics_history['val_loss'])], metrics_history['val_loss'], 'r-', label='Val', alpha=0.7)
        axes[0, 0].set_title('Loss')
        axes[0, 0].set_xlabel('Epoch')
        axes[0, 0].set_ylabel('Loss')
        axes[0, 0].legend()
        axes[0, 0].grid(True, alpha=0.3)
    
    # Sequence accuracy subplot
    if 'train_sequence_accuracy' in metrics_history and 'val_sequence_accuracy' in metrics_history:
        epochs = metrics_history.get('epochs', range(len(metrics_history['train_sequence_accuracy'])))
        if len(metrics_history['train_sequence_accuracy']) > 0:
            axes[0, 1].plot(epochs[:len(metrics_history['train_sequence_accuracy'])], metrics_history['train_sequence_accuracy'], 'b-', label='Train', alpha=0.7)
        if len(metrics_history['val_sequence_accuracy']) > 0:
            axes[0, 1].plot(epochs[:len(metrics_history['val_sequence_accuracy'])], metrics_history['val_sequence_accuracy'], 'r-', label='Val', alpha=0.7)
        axes[0, 1].set_title('Sequence Accuracy')
        axes[0, 1].set_xlabel('Epoch')
        axes[0, 1].set_ylabel('Accuracy')
        axes[0, 1].legend()
        axes[0, 1].grid(True, alpha=0.3)
    
    # Token accuracy subplot
    if 'train_token_accuracy' in metrics_history and 'val_token_accuracy' in metrics_history:
        epochs = metrics_history.get('epochs', range(len(metrics_history['train_token_accuracy'])))
        if len(metrics_history['train_token_accuracy']) > 0:
            axes[1, 0].plot(epochs[:len(metrics_history['train_token_accuracy'])], metrics_history['train_token_accuracy'], 'b-', label='Train', alpha=0.7)
        if len(metrics_history['val_token_accuracy']) > 0:
            axes[1, 0].plot(epochs[:len(metrics_history['val_token_accuracy'])], metrics_history['val_token_accuracy'], 'r-', label='Val', alpha=0.7)
        axes[1, 0].set_title('Token Accuracy')
        axes[1, 0].set_xlabel('Epoch')
        axes[1, 0].set_ylabel('Accuracy')
        axes[1, 0].legend()
        axes[1, 0].grid(True, alpha=0.3)
    
    # Best validation accuracy over time
    if 'val_best_sequence_accuracy' in metrics_history:
        epochs = metrics_history.get('epochs', range(len(metrics_history['val_best_sequence_accuracy'])))
        if len(metrics_history['val_best_sequence_accuracy']) > 0:
            axes[1, 1].plot(epochs[:len(metrics_history['val_best_sequence_accuracy'])], metrics_history['val_best_sequence_accuracy'], 'g-', label='Best Val Acc', alpha=0.7)
        axes[1, 1].set_title('Best Validation Accuracy')
        axes[1, 1].set_xlabel('Epoch')
        axes[1, 1].set_ylabel('Best Accuracy')
        axes[1, 1].legend()
        axes[1, 1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(plots_dir / 'training_summary.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"Plots saved to {plots_dir}")

def create_wandb_style_plots(metrics_history, plots_dir):
    """Create wandb-style plots that match the exact metrics format."""
    plots_dir = Path(plots_dir)
    plots_dir.mkdir(parents=True, exist_ok=True)
    
    # Wandb-style metrics plots
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    fig.suptitle('Training Metrics - Wandb Style', fontsize=16, fontweight='bold')
    
    # Training Loss
    if 'train/loss' in metrics_history and len(metrics_history['train/loss']) > 0:
        steps = metrics_history.get('global_step', range(len(metrics_history['train/loss'])))[:len(metrics_history['train/loss'])]
        axes[0, 0].plot(steps, metrics_history['train/loss'], 'b-', alpha=0.7, linewidth=1)
        axes[0, 0].set_title('train/loss')
        axes[0, 0].set_xlabel('Global Step')
        axes[0, 0].set_ylabel('Loss')
        axes[0, 0].grid(True, alpha=0.3)
    
    # Validation Loss  
    if 'val/loss' in metrics_history and len(metrics_history['val/loss']) > 0:
        epochs = metrics_history.get('epoch', range(len(metrics_history['val/loss'])))[:len(metrics_history['val/loss'])]
        axes[0, 1].plot(epochs, metrics_history['val/loss'], 'r-', alpha=0.7, linewidth=1, marker='o', markersize=3)
        axes[0, 1].set_title('val/loss')
        axes[0, 1].set_xlabel('Epoch')
        axes[0, 1].set_ylabel('Loss')
        axes[0, 1].grid(True, alpha=0.3)
    
    # Training Token Accuracy
    if 'train/token_accuracy' in metrics_history and len(metrics_history['train/token_accuracy']) > 0:
        steps = metrics_history.get('global_step', range(len(metrics_history['train/token_accuracy'])))[:len(metrics_history['train/token_accuracy'])]
        axes[0, 2].plot(steps, metrics_history['train/token_accuracy'], 'g-', alpha=0.7, linewidth=1)
        axes[0, 2].set_title('train/token_accuracy')
        axes[0, 2].set_xlabel('Global Step')
        axes[0, 2].set_ylabel('Accuracy')
        axes[0, 2].grid(True, alpha=0.3)
    
    # Validation Token Accuracy
    if 'val/token_accuracy' in metrics_history and len(metrics_history['val/token_accuracy']) > 0:
        epochs = metrics_history.get('epoch', range(len(metrics_history['val/token_accuracy'])))[:len(metrics_history['val/token_accuracy'])]
        axes[1, 0].plot(epochs, metrics_history['val/token_accuracy'], 'orange', alpha=0.7, linewidth=1, marker='o', markersize=3)
        axes[1, 0].set_title('val/token_accuracy')
        axes[1, 0].set_xlabel('Epoch')
        axes[1, 0].set_ylabel('Accuracy')
        axes[1, 0].grid(True, alpha=0.3)
    
    # Training Sequence Accuracy
    if 'train/sequence_accuracy' in metrics_history and len(metrics_history['train/sequence_accuracy']) > 0:
        steps = metrics_history.get('global_step', range(len(metrics_history['train/sequence_accuracy'])))[:len(metrics_history['train/sequence_accuracy'])]
        axes[1, 1].plot(steps, metrics_history['train/sequence_accuracy'], 'purple', alpha=0.7, linewidth=1)
        axes[1, 1].set_title('train/sequence_accuracy')
        axes[1, 1].set_xlabel('Global Step') 
        axes[1, 1].set_ylabel('Accuracy')
        axes[1, 1].grid(True, alpha=0.3)
    
    # Validation Sequence Accuracy
    if 'val/sequence_accuracy' in metrics_history and len(metrics_history['val/sequence_accuracy']) > 0:
        epochs = metrics_history.get('epoch', range(len(metrics_history['val/sequence_accuracy'])))[:len(metrics_history['val/sequence_accuracy'])]
        axes[1, 2].plot(epochs, metrics_history['val/sequence_accuracy'], 'red', alpha=0.7, linewidth=1, marker='o', markersize=3)
        axes[1, 2].set_title('val/sequence_accuracy')
        axes[1, 2].set_xlabel('Epoch')
        axes[1, 2].set_ylabel('Accuracy')
        axes[1, 2].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(plots_dir / 'wandb_style_metrics.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    # Learning rate plot
    if 'train/learning_rate' in metrics_history and len(metrics_history['train/learning_rate']) > 0:
        plt.figure(figsize=(10, 6))
        steps = metrics_history.get('global_step', range(len(metrics_history['train/learning_rate'])))[:len(metrics_history['train/learning_rate'])]
        plt.plot(steps, metrics_history['train/learning_rate'], 'b-', alpha=0.7, linewidth=1)
        plt.title('train/learning_rate')
        plt.xlabel('Global Step')
        plt.ylabel('Learning Rate')
        plt.grid(True, alpha=0.3)
        plt.savefig(plots_dir / 'learning_rate.png', dpi=300, bbox_inches='tight')
        plt.close()
    
    print(f"Wandb-style plots saved to {plots_dir}")

def train_looped(
    # Data parameters
    group: str,
    k: int,  # Data parameter
    data_dir: Path = Path(__file__).parent.parent / "data",
    strict_len: bool = False,
    train_size: float = 0.8,
    tagging: bool = True,
    max_samples: Optional[int] = None,
    # Model parameters
    d_model: int = 512,
    n_heads: int = 8,
    n_layers: int = 18,
    n_recurrences: int = 1,  # Number of loops/recurrences through the model
    dropout_rate: float = 0.0,
    rope_base: float = 10000.0,
    max_len: int = 2048,
    # Training parameters
    epochs: int = 500,
    batch_size: int = 32,
    lr: float = 1e-4,
    beta1: float = 0.9,
    beta2: float = 0.999,
    op_eps: float = 1e-8,
    weight_decay: float = 0.01,
    # Scheduling parameters
    warmup_steps: int = 500,
    scheduler_type: str = "cosine",  # "cosine", "linear", or "none"
    min_lr_ratio: float = 0.1,  # minimum lr as ratio of initial lr
    compile: bool = False,
    gradient_clip: Optional[float] = None,
    max_val_acc: Optional[float] = 0.99,
    # Misc
    log_level: str = "INFO",
    seed: int = randint(0, 2**32 - 1),
    project_name: str = "word_problem_trns",
    run_name: Optional[str] = None,
    logging: bool = True,
):
    """Train looped GPT model."""
    set_seed(seed)

    accelerator = Accelerator(log_with="wandb") if logging else Accelerator()
    log.setLevel(log_level)

    # Load dataset
    datadict = get_dataset(
        group=group,
        k=k,
        strict_len=strict_len,
        train_size=train_size,
        data_dir=data_dir,
        supervised=tagging,
        max_samples=max_samples,
    )
    dataset = datadict["dataset"]
    n_vocab = datadict["n_vocab"]
    tokenizer = datadict["tokenizer"]
    collate_fn = partial(pad_collate, pad_token_id=tokenizer.pad_token_id)

    # Set up logger
    project_hps = {
        "batch_size": batch_size,
        "betas": (beta1, beta2),
        "compile": compile,
        "d_model": d_model,
        "dropout_rate": dropout_rate,
        "epochs": epochs,
        "eps": op_eps,
        "group": group,
        "gradient_clip": gradient_clip,
        "k": k,
        "n_recurrences": n_recurrences,
        "lr": lr,
        "max_len": max_len,
        "max_samples": max_samples,
        "max_val_acc": max_val_acc,
        "n_heads": n_heads,
        "n_layers": n_layers,
        "n_vocab": n_vocab,
        "rope_base": rope_base,
        "seed": seed,
        "strict_len": strict_len,
        "tagging": tagging,
        "train_size": train_size,
        "weight_decay": weight_decay,
    }

    init_kwargs = {"config": project_hps}
    # Construct run_name dynamically if not provided
    if run_name is None:
        run_name = f"{group.lower()}_k{k}_{n_layers}layers_{n_recurrences}recur_lr{lr}_warmup{warmup_steps}_{scheduler_type}_looped"
    
    if run_name is not None:
        init_kwargs["init_kwargs"] = {"wandb": {"name": run_name}}

    accelerator.init_trackers(
        project_name,
        **init_kwargs,
    )

    log.info(f"Config: {pformat(project_hps)}")
    log.info(f"Dataset: {dataset}")

    # Create model config
    from dataclasses import dataclass

    @dataclass
    class ModelArgs:
        d_model: int
        n_heads: int
        n_layers: int
        vocab_size: int
        max_len: int
        rope_base: float
        dropout_rate: float
        n_recurrences: int

    config = ModelArgs(
        d_model=d_model,
        n_heads=n_heads,
        n_layers=n_layers,
        vocab_size=n_vocab,
        max_len=max_len,
        rope_base=rope_base,
        dropout_rate=dropout_rate,
        n_recurrences=n_recurrences
    )
    
    # only middle 6 layers
    config.loop_start_layer = 3
    config.loop_end_layer = 9
    
    if tagging:
        class LoopedModel(torch.nn.Module):
            def __init__(self, config):
                super().__init__()
                self.gpt = LoopedGPT(config)
                self.num_parameters = sum(p.numel() for p in self.parameters())
                
            def forward(self, input_ids):
                logits, _, num_iterations = self.gpt(input_ids)
                return logits
        
        model = LoopedModel(config)
    else:
        raise NotImplementedError("Looped model only supports tagging")

    if compile:
        log.info("Compiling model...")
        model = torch.compile(model)
        log.info("Model compiled!")

    log.info(f"Model: {model}")
    log.info(
        f"Number of parameters: {humanize.intword(model.num_parameters)}"
        f" ({model.num_parameters})"
    )
    log.info(f"Accelerator state: {accelerator.state}")

    device = accelerator.device
    model = model.to(device)
    optimizer = optim.AdamW(
        model.parameters(),
        lr=lr,
        betas=(beta1, beta2),
        eps=op_eps,
        weight_decay=weight_decay,
    )
    
    if train_size < 1:
        train_dataloader = DataLoader(
            dataset["train"],
            shuffle=True,
            batch_size=batch_size,
            collate_fn=collate_fn,
        )
        eval_dataloader = DataLoader(
            dataset["test"],
            shuffle=False,
            batch_size=batch_size,
            collate_fn=collate_fn,
        )
    else:
        train_dataloader = DataLoader(
            dataset,
            shuffle=True,
            batch_size=batch_size,
            collate_fn=collate_fn,
        )
        eval_dataloader = DataLoader(
            dataset,
            shuffle=True,
            batch_size=batch_size,
            collate_fn=collate_fn,
        )

    # Calculate total training steps for scheduler
    steps_per_epoch = len(train_dataloader)
    total_steps = epochs * steps_per_epoch
    
    # Create scheduler
    scheduler = create_scheduler(
        optimizer, 
        scheduler_type=scheduler_type, 
        warmup_steps=warmup_steps, 
        total_steps=total_steps,
        min_lr_ratio=min_lr_ratio
    )

    model, optimizer, train_dataloader, eval_dataloader = accelerator.prepare(
        model, optimizer, train_dataloader, eval_dataloader
    )
    
    # Prepare scheduler if it exists
    if scheduler is not None:
        scheduler = accelerator.prepare(scheduler)

    metric_fns = {
        "loss": ce_loss,
        "sequence_accuracy": token_accuracy,
    }

    if tagging:
        metric_fns["sequence_accuracy"] = sequence_accuracy
        metric_fns["token_accuracy"] = token_accuracy

    global_step = 0
    best_val_acc = 0.0
    for epoch in (n_bar := tqdm(range(epochs), desc="Epochs", position=0, leave=False)):
        model.train()
        train_results = []
        for batch in (
            t_bar := tqdm(train_dataloader, desc="Train", position=1, leave=False)
        ):
            global_step += 1
            optimizer.zero_grad()

            source = batch["input_ids"]
            target = batch["labels"]

            output = model(source)

            predictions, references = accelerator.gather_for_metrics((output, target))
            train_results.append(
                compute_metrics(
                    [(predictions, references)],
                    tokenizer=tokenizer,
                    metric_fns=metric_fns,
                    prefix="train",
                )
            )

            target = target.flatten()
            output = output.flatten(end_dim=-2)
            loss = F.cross_entropy(output, target)

            if global_step % 100 == 0:
                log.debug(f"preds: {predictions.argmax(dim=-1)}")
                log.debug(f"trgts: {references}")

            accelerator.backward(loss)

            if gradient_clip is not None:
                torch.nn.utils.clip_grad_norm_(
                    model.parameters(), gradient_clip, norm_type=2.0
                )

            optimizer.step()
            
            # Step the scheduler if it exists
            if scheduler is not None:
                scheduler.step()

            t_bar.set_postfix({"loss": f"{loss.item():.5f}"})

            # Log training metrics every 50 steps
            if global_step % 50 == 0:
                step_train_metrics = reduce_metrics(train_results[-min(50, len(train_results)):])
                accelerator.log(step_train_metrics, step=global_step)
                accelerator.log({"step": global_step}, step=global_step)

        accelerator.log({"epoch": epoch}, step=global_step)
        if train_results:
            accelerator.log(reduce_metrics(train_results), step=global_step)

        model.eval()
        eval_results = []
        for batch in tqdm(eval_dataloader, desc="Eval", position=1, leave=False):
            source = batch["input_ids"]
            target = batch["labels"]
            with torch.no_grad():
                output = model(source)

            predictions, references = accelerator.gather_for_metrics((output, target))

            eval_results.append(
                compute_metrics(
                    [(predictions, references)],
                    prefix="val",
                    tokenizer=tokenizer,
                    metric_fns=metric_fns,
                )
            )

        eval_metrics = reduce_metrics(eval_results)

        if eval_metrics["val/sequence_accuracy"] > best_val_acc:
            best_val_acc = eval_metrics["val/sequence_accuracy"]

        eval_metrics["val/best_sequence_accuracy"] = best_val_acc
        accelerator.log(eval_metrics, step=global_step)
        n_bar.set_postfix({"val/acc": f"{eval_metrics['val/sequence_accuracy']:.3f}"})

        # if max_val_acc is not None and best_val_acc >= max_val_acc:
        #     log.info(f"Validation accuracy reached {max_val_acc}. Stopping training.")
        #     break

    log.info(eval_metrics)
    accelerator.end_training()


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
    exp_name = training_config.exp_name or f"{dataset_config.group}_k{dataset_config.k}_{model_config.n_layers}layers_{model_config.n_recurrences}recur"
    exp_dir = Path(__file__).parent.parent / "experiments" / f"{exp_name}_{timestamp}"
    exp_dir.mkdir(parents=True, exist_ok=True)
    
    # Create subdirectories
    (exp_dir / "checkpoints").mkdir(exist_ok=True)
    (exp_dir / "plots").mkdir(exist_ok=True)
    (exp_dir / "logs").mkdir(exist_ok=True)

    # Disable wandb logging for local experiments
    accelerator = Accelerator()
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

    # Set up logger
    project_hps = {
        "batch_size": training_config.batch_size,
        "betas": (training_config.beta1, training_config.beta2),
        "compile": training_config.compile,
        "d_model": model_config.d_model,
        "dropout_rate": model_config.dropout_rate,
        "epochs": training_config.epochs,
        "eps": training_config.op_eps,
        "group": dataset_config.group,
        "gradient_clip": training_config.gradient_clip,
        "k": dataset_config.k,
        "n_recurrences": model_config.n_recurrences,
        "lr": training_config.lr,
        "max_len": model_config.max_len,
        "max_samples": dataset_config.max_samples,
        "max_val_acc": training_config.max_val_acc,
        "n_heads": model_config.n_heads,
        "n_layers": model_config.n_layers,
        "n_vocab": n_vocab,
        "rope_base": model_config.rope_base,
        "seed": training_config.seed,
        "strict_len": dataset_config.strict_len,
        "tagging": dataset_config.tagging,
        "train_size": dataset_config.train_size,
        "weight_decay": training_config.weight_decay,
        "experiment_dir": str(exp_dir),
        "timestamp": timestamp,
    }

    # Save configuration to experiment directory
    with open(exp_dir / "config.json", "w") as f:
        json.dump(project_hps, f, indent=2)
    
    # Construct run_name dynamically if not provided
    if training_config.run_name is None:
        training_config.run_name = f"{dataset_config.group.lower()}_k{dataset_config.k}_{model_config.n_layers}layers_{model_config.n_recurrences}recur_lr{training_config.lr}_warmup{training_config.warmup_steps}_{training_config.scheduler_type}_looped"
    
    # Initialize comprehensive metrics tracking (wandb-like) - will add model info after model creation
    metrics_history = {
        # Training metrics (step-level)
        "train/loss": [],
        "train/token_accuracy": [],
        "train/sequence_accuracy": [], 
        "train/learning_rate": [],
        
        # Validation metrics (epoch-level)
        "val/loss": [],
        "val/token_accuracy": [],
        "val/sequence_accuracy": [],
        "val/best_sequence_accuracy": [],
        
        # Meta information
        "epoch": [],
        "iteration": [],
        "global_step": [],
        
        # Additional training details  
        "training_started": True
    }

    log.info(f"Config: {pformat(project_hps)}")
    log.info(f"Dataset: {dataset}")

    # Create model config for LoopedGPT
    from dataclasses import dataclass

    @dataclass
    class LoopedModelConfig:
        d_model: int
        n_heads: int
        n_layers: int
        vocab_size: int
        max_len: int
        rope_base: float
        dropout_rate: float
        n_recurrences: int
        loop_start_layer: int
        loop_end_layer: int
        k: int
        adapter_init_identity: bool

    config = LoopedModelConfig(
        d_model=model_config.d_model,
        n_heads=model_config.n_heads,
        n_layers=model_config.n_layers,
        vocab_size=model_config.vocab_size,
        max_len=model_config.max_len,
        rope_base=model_config.rope_base,
        dropout_rate=model_config.dropout_rate,
        n_recurrences=model_config.n_recurrences,
        loop_start_layer=model_config.loop_start_layer,
        loop_end_layer=model_config.loop_end_layer,
        k=model_config.k if model_config.k is not None else model_config.n_recurrences,
        adapter_init_identity=model_config.adapter_init_identity
    )
    
    if dataset_config.tagging:
        class LoopedModel(torch.nn.Module):
            def __init__(self, config):
                super().__init__()
                self.gpt = LoopedGPT(config)
                self.num_parameters = sum(p.numel() for p in self.parameters())
                
            def forward(self, input_ids):
                logits, _, num_iterations = self.gpt(input_ids)
                return logits
        
        model = LoopedModel(config)
    else:
        raise NotImplementedError("Looped model only supports tagging")

    if training_config.compile:
        log.info("Compiling model...")
        model = torch.compile(model)
        log.info("Model compiled!")

    # Add model parameters to metrics after model creation
    metrics_history["model_parameters"] = model.num_parameters
    
    # Save initial metrics state
    with open(exp_dir / "logs" / "metrics_wandb_format.json", "w") as f:
        json.dump({"model_parameters": model.num_parameters, "training_started": True}, f, indent=2)

    log.info(f"Model: {model}")
    log.info(
        f"Number of parameters: {humanize.intword(model.num_parameters)}"
        f" ({model.num_parameters})"
    )
    log.info(f"Accelerator state: {accelerator.state}")

    device = accelerator.device
    model = model.to(device)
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
            shuffle=True,
            batch_size=training_config.batch_size,
            collate_fn=collate_fn,
        )

    # Calculate total training steps for scheduler
    steps_per_epoch = len(train_dataloader)
    total_steps = training_config.epochs * steps_per_epoch
    
    # Create scheduler
    scheduler = create_scheduler(
        optimizer, 
        scheduler_type=training_config.scheduler_type, 
        warmup_steps=training_config.warmup_steps, 
        total_steps=total_steps,
        min_lr_ratio=training_config.min_lr_ratio
    )

    model, optimizer, train_dataloader, eval_dataloader = accelerator.prepare(
        model, optimizer, train_dataloader, eval_dataloader
    )
    
    # Prepare scheduler if it exists
    if scheduler is not None:
        scheduler = accelerator.prepare(scheduler)

    metric_fns = {
        "loss": ce_loss,
        "sequence_accuracy": token_accuracy,
    }

    if dataset_config.tagging:
        metric_fns["sequence_accuracy"] = sequence_accuracy
        metric_fns["token_accuracy"] = token_accuracy

    global_step = 0
    best_val_acc = 0.0
    
    # Save initial model
    torch.save({
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'epoch': 0,
        'global_step': 0,
        'best_val_acc': 0.0,
        'config': project_hps
    }, exp_dir / "checkpoints" / "initial_model.pt")
    
    for epoch in (n_bar := tqdm(range(training_config.epochs), desc="Epochs", position=0, leave=False)):
        model.train()
        train_results = []
        for batch in (
            t_bar := tqdm(train_dataloader, desc="Train", position=1, leave=False)
        ):
            global_step += 1
            optimizer.zero_grad()

            source = batch["input_ids"]
            target = batch["labels"]

            output = model(source)

            predictions, references = accelerator.gather_for_metrics((output, target))
            train_results.append(
                compute_metrics(
                    [(predictions, references)],
                    tokenizer=tokenizer,
                    metric_fns=metric_fns,
                    prefix="train",
                )
            )

            target = target.flatten()
            output = output.flatten(end_dim=-2)
            loss = F.cross_entropy(output, target)

            if global_step % 100 == 0:
                log.debug(f"preds: {predictions.argmax(dim=-1)}")
                log.debug(f"trgts: {references}")

            accelerator.backward(loss)

            if training_config.gradient_clip is not None:
                torch.nn.utils.clip_grad_norm_(
                    model.parameters(), training_config.gradient_clip, norm_type=2.0
                )

            optimizer.step()
            
            # Step the scheduler if it exists
            if scheduler is not None:
                scheduler.step()

            t_bar.set_postfix({"loss": f"{loss.item():.5f}"})

            # Log training metrics every 50 steps (wandb-like format)
            if global_step % 50 == 0:
                step_train_metrics = reduce_metrics(train_results[-min(50, len(train_results)):])
                current_lr = optimizer.param_groups[0]['lr']
                
                # Create wandb-like log entry
                wandb_log_entry = {
                    "iteration": global_step,
                    "global_step": global_step,
                    "train/learning_rate": current_lr,
                }
                
                # Add training metrics with wandb naming convention
                for key, value in step_train_metrics.items():
                    if key.startswith("train/"):
                        wandb_log_entry[key] = value
                
                # Store in metrics history
                for metric_name, metric_value in wandb_log_entry.items():
                    if metric_name not in metrics_history:
                        metrics_history[metric_name] = []
                    metrics_history[metric_name].append(metric_value)
                
                # Save step-level metrics to file
                with open(exp_dir / "logs" / f"metrics_step_{global_step}.json", "w") as f:
                    json.dump(wandb_log_entry, f, indent=2)

        # Log epoch-level training metrics (wandb format)
        if train_results:
            epoch_train_metrics = reduce_metrics(train_results)
            
            # Create epoch summary entry
            epoch_summary = {
                "epoch": epoch,
                "iteration": global_step,
                "global_step": global_step,
            }
            
            # Add training metrics 
            for key, value in epoch_train_metrics.items():
                epoch_summary[key] = value
            
            # Store epoch metrics
            for metric_name, metric_value in epoch_summary.items():
                if metric_name not in metrics_history:
                    metrics_history[metric_name] = []
                metrics_history[metric_name].append(metric_value)

        model.eval()
        eval_results = []
        for batch in tqdm(eval_dataloader, desc="Eval", position=1, leave=False):
            source = batch["input_ids"]
            target = batch["labels"]
            with torch.no_grad():
                output = model(source)

            predictions, references = accelerator.gather_for_metrics((output, target))

            eval_results.append(
                compute_metrics(
                    [(predictions, references)],
                    prefix="val",
                    tokenizer=tokenizer,
                    metric_fns=metric_fns,
                )
            )

        eval_metrics = reduce_metrics(eval_results)

        if eval_metrics["val/sequence_accuracy"] > best_val_acc:
            best_val_acc = eval_metrics["val/sequence_accuracy"]
            # Save best model
            torch.save({
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'epoch': epoch,
                'global_step': global_step,
                'best_val_acc': best_val_acc,
                'config': project_hps
            }, exp_dir / "checkpoints" / "best_model.pt")

        # Create comprehensive validation log entry (wandb format)
        eval_metrics["val/best_sequence_accuracy"] = best_val_acc
        
        val_log_entry = {
            "epoch": epoch,
            "iteration": global_step,
            "global_step": global_step,
            **eval_metrics,  # Include all validation metrics with val/ prefix
            "best_val_sequence_accuracy": best_val_acc  # Also log without prefix for compatibility
        }
        
        # Store validation metrics in history
        for key, value in val_log_entry.items():
            if key not in metrics_history:
                metrics_history[key] = []
            metrics_history[key].append(value)
        
        # Save epoch-level metrics file  
        with open(exp_dir / "logs" / f"metrics_epoch_{epoch}.json", "w") as f:
            json.dump(val_log_entry, f, indent=2)
        
        n_bar.set_postfix({"val/acc": f"{eval_metrics['val/sequence_accuracy']:.3f}"})
        
        # Save checkpoint every 50 epochs
        if (epoch + 1) % 50 == 0:
            torch.save({
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'epoch': epoch,
                'global_step': global_step,
                'best_val_acc': best_val_acc,
                'config': project_hps
            }, exp_dir / "checkpoints" / f"checkpoint_epoch_{epoch+1}.pt")
        
        # Save complete metrics history (wandb format)
        with open(exp_dir / "logs" / "metrics_wandb_format.json", "w") as f:
            json.dump(metrics_history, f, indent=2)
            
        # Also save legacy format for compatibility
        with open(exp_dir / "logs" / "metrics.json", "w") as f:
            json.dump(metrics_history, f, indent=2)

        # if training_config.max_val_acc is not None and best_val_acc >= training_config.max_val_acc:
        #     log.info(f"Validation accuracy reached {training_config.max_val_acc}. Stopping training.")
        #     break

    log.info(eval_metrics)
    
    # Create final training summary (wandb-like)
    final_summary = {
        "training_completed": True,
        "total_epochs": training_config.epochs,
        "total_iterations": global_step,
        "final_train_loss": metrics_history.get("train/loss", [0])[-1] if metrics_history.get("train/loss") else 0,
        "final_val_loss": eval_metrics.get("val/loss", 0),
        "final_val_sequence_accuracy": eval_metrics.get("val/sequence_accuracy", 0),
        "final_val_token_accuracy": eval_metrics.get("val/token_accuracy", 0),
        "best_val_sequence_accuracy": best_val_acc,
        "model_parameters": model.num_parameters,
        "experiment_directory": str(exp_dir)
    }
    
    # Update metrics history with final summary
    for key, value in final_summary.items():
        metrics_history[f"final_{key}"] = value
    
    # Save final model
    torch.save({
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'epoch': training_config.epochs,
        'global_step': global_step,
        'best_val_acc': best_val_acc,
        'config': project_hps
    }, exp_dir / "checkpoints" / "final_model.pt")
    
    # Save final metrics summary
    with open(exp_dir / "logs" / "final_summary.json", "w") as f:
        json.dump(final_summary, f, indent=2)
    
    # Save complete metrics history with final data
    with open(exp_dir / "logs" / "metrics_wandb_format.json", "w") as f:
        json.dump(metrics_history, f, indent=2)
    
    # Create and save plots
    create_training_plots(metrics_history, exp_dir / "plots")
    create_wandb_style_plots(metrics_history, exp_dir / "plots")
    
    log.info(f"Training completed. Results saved to: {exp_dir}")
    log.info(f"Best validation accuracy: {best_val_acc:.4f}")
    log.info(f"Final summary: {final_summary}")
    
    return exp_dir, best_val_acc


if __name__ == "__main__":
    fire.Fire()
