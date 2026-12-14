from datasets import load_dataset

from config import DATA_DIR, DatasetConfig
from dataprocessing.processing_tools import (
    normalize_text,
    write_texts,
    limit_tokens,
    split_documents
)


def get_texts(split="train"):

    dataset = load_dataset(
        "microsoft/orca-math-word-problems-200k",
        split="train",
        streaming=True
    )

    dataset = dataset.shuffle(seed=42, buffer_size=10000)

    def format_documents():

        for sample in dataset:

            question = normalize_text(sample["question"])
            solution = normalize_text(sample["answer"])

            text = f"""Question: {question}
Solution: {solution}"""

            if question and solution:
                yield {"text": text}

    yield from split_documents(
        format_documents(),
        split=split
    )


def add_math(tokenizer):

    train_tokens = int(
        DatasetConfig.TOTAL_TOKENS *
        DatasetConfig.MATH_RATIO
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