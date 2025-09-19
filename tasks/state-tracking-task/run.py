"""Main entry point for training models."""

import os
import sys

import fire

# Add root directory to sys.path for absolute imports
sys.path.append(os.path.join(os.path.dirname(__file__), '..', '..'))

from src.train import (
    train_mlp,
    train_trns,
    train_mamba,
    train_s4,
    train_ids4,
    train_srn,
    train_gru,
    train_lstm,
    train_looped,
)


if __name__ == "__main__":
    fire.Fire()
