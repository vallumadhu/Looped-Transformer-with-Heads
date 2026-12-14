
from datasets import load_dataset

from config import DATA_DIR, DatasetConfig
from dataprocessing.processing_tools import (
    normalize_text,
    write_texts,
    limit_tokens
)


def get_texts(split="train"):

    dataset = load_dataset(
        "openai/gsm8k",
        "main",
        split=split,
        streaming=True
    )

    for sample in dataset:

        question = normalize_text(sample["question"])
        answer = normalize_text(sample["answer"])

        text = f"""Question: {question}
Solution: {answer}"""

        if question and answer:
            yield text


def add_gsm8k(tokenizer):

    train_tokens = int(
        DatasetConfig.TOTAL_TOKENS *
        DatasetConfig.GSM8K_RATIO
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
            get_texts("test"),
            tokenizer,
            val_tokens
        ),
        path=DATA_DIR / "validation.txt",
        append=True
    )
