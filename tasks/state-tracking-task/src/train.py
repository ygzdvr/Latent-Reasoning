
import logging
from functools import partial
from pathlib import Path
from pprint import pformat
from random import randint
from typing import Union, Optional

import fire
import humanize
import torch
import torch.nn.functional as F
from accelerate import Accelerator
from accelerate.logging import get_logger
from accelerate.utils import set_seed
from dotenv import load_dotenv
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

    accelerator = Accelerator(log_with="wandb") if training_config.logging else Accelerator()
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
    }

    init_kwargs = {"config": project_hps}
    # Construct run_name dynamically if not provided
    if training_config.run_name is None:
        training_config.run_name = f"{dataset_config.group.lower()}_k{dataset_config.k}_{model_config.n_layers}layers_{model_config.n_recurrences}recur_lr{training_config.lr}_warmup{training_config.warmup_steps}_{training_config.scheduler_type}_looped"
    
    if training_config.run_name is not None:
        init_kwargs["init_kwargs"] = {"wandb": {"name": training_config.run_name}}

    accelerator.init_trackers(
        training_config.project_name,
        **init_kwargs,
    )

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

        # if training_config.max_val_acc is not None and best_val_acc >= training_config.max_val_acc:
        #     log.info(f"Validation accuracy reached {training_config.max_val_acc}. Stopping training.")
        #     break

    log.info(eval_metrics)
    accelerator.end_training()


if __name__ == "__main__":
    fire.Fire()
