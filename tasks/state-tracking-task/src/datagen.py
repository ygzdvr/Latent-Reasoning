import logging
import os
import random
from functools import partial, reduce
from itertools import product
from pathlib import Path
from typing import Union, Optional, List

import fire
import polars as pl
from abstract_algebra.finite_algebras import (
    FiniteAlgebra,
    generate_cyclic_group,
    generate_symmetric_group,
)
from accelerate.logging import get_logger
from datasets import concatenate_datasets, load_dataset
from ordered_set import OrderedSet
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import WhitespaceSplit
from tokenizers.processors import TemplateProcessing
from transformers import PreTrainedTokenizerFast

from .utils import SpecialTokens, tokenize
from .configs import DatasetArgs

log = get_logger(__name__)


def get_dataset(
    group: str,
    k: int,
    strict_len: bool,
    train_size: float,
    data_dir: Union[str, Path],
    supervised: bool = True,
    max_samples: Optional[int] = None,
) -> dict:
    """Construct dataset."""
    assert train_size > 0 and train_size <= 1, "`train_size` must be in (0,1]"
    
    # Convert data_dir to Path if it's a string
    data_dir = Path(data_dir)

    if strict_len:
        assert k > 1, "`k` must be at least 2"
        # For strict_len, just use the specific k value
        data_paths = [data_dir / f"{group}={k}.csv"]
        if not data_paths[0].exists():
            raise FileNotFoundError(f"You must have data for {group}={k}. Looking for: {data_paths[0]}")
        log.info("Constructing dataset from:")
        log.info("  " + "\n  ".join(map(str, data_paths)))
    else:
        data_paths = [data_dir / f"{group}={i}.csv" for i in range(2, k + 1)]
        data_paths = [p for p in data_paths if p.exists()]
        if not data_paths:
            raise FileNotFoundError(f"No data files found for {group} in {data_dir}")
        data_paths = list(OrderedSet(data_paths))
        log.info("Constructing dataset from:")
        log.info("  " + "\n  ".join(map(str, data_paths)))

    # All unique tokens can be found by looking at the k=2 inputs. We create a
    # a dictionary mapping each token to its index in the vocabulary and use this
    # to construct the tokenizer.
    unique_tokens = (
        pl.read_csv(data_paths[0])
        .select(pl.col("input").map_batches(lambda x: x.str.split(" ")))
        .explode("input")
        .unique()["input"]
        .to_list()
    )
    unique_tokens = {t: int(t) for t in unique_tokens}

    tokenizer_base = Tokenizer(WordLevel())
    tokenizer_base.pre_tokenizer = WhitespaceSplit()
    tokenizer_base.add_tokens(sorted(list(unique_tokens.keys()), key=lambda x: int(x)))
    tokenizer_base.add_special_tokens(SpecialTokens.values())
    tokenizer_base.post_processor = TemplateProcessing(
        single=f"{SpecialTokens.BOS.value} $A",
        special_tokens=[
            (SpecialTokens.BOS.value, tokenizer_base.token_to_id(SpecialTokens.BOS.value))
        ],
    )
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=tokenizer_base,
        bos_token=SpecialTokens.BOS.value,
        unk_token=SpecialTokens.UNK.value,
        eos_token=SpecialTokens.EOS.value,
        sep_token=SpecialTokens.SEP.value,
        cls_token=SpecialTokens.CLS.value,
        mask_token=SpecialTokens.MASK.value,
        pad_token=SpecialTokens.PAD.value,
    )
    tokenizer.padding_side = "right"
    tokenize_map = partial(tokenize, tokenizer=tokenizer, supervised=supervised)

    # Construct dataset
    if len(data_paths) == 1:
        dataset = (
            load_dataset("csv", data_files=str(data_paths[0]), split="all")
            .remove_columns(["seed"])
            .map(tokenize_map, batched=True)
            .remove_columns(["input", "target", "token_type_ids"])
        )
        if max_samples is not None:
            num_samples = min(len(dataset), max_samples)
            dataset = dataset.select(range(num_samples))
        if train_size < 1:
            dataset = dataset.train_test_split(train_size=train_size)
    else:
        train_data = [
            load_dataset("csv", data_files=str(d_path), split="all")
            .remove_columns(["seed"])
            .map(tokenize_map, batched=True)
            .remove_columns(["input", "target", "token_type_ids"])
            for d_path in data_paths[:-1]
        ]
        k_data = (
            load_dataset("csv", data_files=str(data_paths[-1]), split="all")
            .remove_columns(["seed"])
            .map(tokenize_map, batched=True)
            .remove_columns(["input", "target", "token_type_ids"])
        )

        if max_samples is not None:
            k_data = k_data.select(range(min(len(k_data), max_samples)))
            train_data = [t.select(range(min(len(t), max_samples))) for t in train_data]

        train_data = concatenate_datasets(train_data)

        if train_size < 1:
            dataset = k_data.train_test_split(train_size=train_size)
            dataset["train"] = concatenate_datasets([dataset["train"], train_data])
        else:
            dataset = concatenate_datasets([train_data, k_data])

    return {
        "dataset": dataset.with_format("torch"),
        "tokenizer": tokenizer,
        "n_vocab": tokenizer_base.get_vocab_size(with_added_tokens=True),
    }


def get_dataset_from_config(config: DatasetArgs) -> dict:
    """Construct dataset using DatasetArgs configuration."""
    return get_dataset(
        group=config.group,
        k=config.k,
        strict_len=config.strict_len,
        train_size=config.train_size,
        data_dir=config.data_dir,
        supervised=config.supervised,
        max_samples=config.max_samples,
    )


"""Generates data for the group sequence prediction task."""


def group_reduce(lhs: Union[str, int], rhs: int, G) -> int:  # noqa: N803
    """Reduce a sequence of group elements to a single element."""
    if isinstance(lhs, str):
        prod = G.op(lhs, G.elements[rhs])
    else:
        prod = G.op(G.elements[lhs], G.elements[rhs])

    return G.elements.index(prod)


def generate_group(g: (str, int)) -> FiniteAlgebra:
    """Generate an group from a string identifier."""
    if g[0] == "S":
        return generate_symmetric_group(g[1])
    elif g[0] == "Z":
        return generate_cyclic_group(g[1])
    elif g[0] == "A":
        s_n = generate_symmetric_group(g[1])
        a_n = s_n.commutator_subalgebra()
        a_n.name = f"A{g[1]}"
        return a_n
    else:
        raise ValueError("Group must be one of S, Z, or A")


def main(
    group: str,
    k: Union[int, List[int]] = 10,
    samples: Optional[int] = None,
    data_dir: Union[str, Path] = Path(__file__).parent.parent / "data",
    seed: int = random.randint(0, 1_000_000),
    overwrite: bool = False,
):
    """Generate data for the group sequence prediction task."""
    data_path = data_dir / f"{group}={k}.csv"
    if data_path.exists() and not overwrite:
        print(
            f"Data already exists at {data_path}. Use `--overwrite` to regenerate file."
        )
        return

    random.seed(seed)
    print(f"Using seed {seed}")

    group_ids = [(g[0], int(g[1:])) for g in group.split("_x_")]
    for g in group_ids:
        assert g[0] in ["S", "Z", "A"], "Groups must be one of S, Z, or A"
    group_list = [generate_group(g) for g in group_ids]
    group_prod = reduce(lambda x, y: x * y, group_list)

    num_elements = len(group_prod.elements)
    num_unique_sequences = num_elements**k

    if samples is None:
        print(
            f"Generating all {num_elements} ^ {k} = " f"{num_elements ** k} sequences."
        )
        print("Output data will not be shuffled.")

        sequences = product(range(num_elements), repeat=k)

    else:
        if samples > num_unique_sequences:
            print(
                f"Warning: {samples} > {num_unique_sequences}. I will only"
                f" generate {num_unique_sequences} examples."
            )
            samples = num_unique_sequences
        print(f"Randomly sampling {samples} sequences.")
        sequences = set()
        while len(sequences) < samples:
            sequences.add(tuple(random.choices(range(num_elements), k=k)))
        sequences = list(sequences)

    examples = []
    for seq in sequences:
        acc = 0
        scanned = [acc := group_reduce(lhs=acc, rhs=x, G=group_prod) for x in seq]
        examples.append(
            {
                "seed": seed,
                "input": " ".join(map(str, seq)),
                "target": " ".join(map(str, scanned)),
            }
        )
    ex_df = pl.from_dicts(examples)
    if not os.path.exists(data_dir):
        os.mkdir(data_dir)
    print(f"Writing data to `{data_path}`")
    ex_df.write_csv(data_path)


if __name__ == "__main__":
    fire.Fire(main)
