from datasets import load_dataset
from config import DATA_DIR, DatasetConfig
from dataprocessing.processing_tools import (
    normalize_text,
    write_texts,
    limit_tokens
)


def get_texts(split="train"):

    dataset = load_dataset(
        "roneneldan/TinyStories",
        split=split,
        streaming=True
    )

    for sample in dataset:

        text = normalize_text(sample["text"])

        if text:
            yield text


def add_tinystories(tokenizer):

    train_tokens = int(
        DatasetConfig.TOTAL_TOKENS *
        DatasetConfig.TINYSTORIES_RATIO
    )

    val_tokens = int(
        train_tokens * DatasetConfig.VALIDATION_RATIO
    )

    write_texts(
        texts=limit_tokens(
            get_texts("train"),
            tokenizer,
            train_tokens
        ),
        path=DATA_DIR / "train.txt",
        append=True
    )

    write_texts(
        texts=limit_tokens(
            get_texts("validation"),
            tokenizer,
            val_tokens
        ),
        path=DATA_DIR / "validation.txt",
        append=True
    )