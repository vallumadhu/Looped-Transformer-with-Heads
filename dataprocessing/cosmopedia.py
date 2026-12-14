from datasets import load_dataset
from config import DATA_DIR, DatasetConfig
from dataprocessing.processing_tools import write_texts,limit_tokens,split_documents


def get_texts(split="train"):

    dataset = load_dataset(
        "HuggingFaceTB/smollm-corpus",
        "cosmopedia-v2",
        split="train",
        streaming=True
    )

    yield from split_documents(dataset, split)


def add_cosmopedia(tokenizer):

    train_tokens = int(
        DatasetConfig.TOTAL_TOKENS *
        DatasetConfig.COSMOPEDIA_RATIO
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