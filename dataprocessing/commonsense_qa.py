
from datasets import load_dataset

from config import DATA_DIR, DatasetConfig
from dataprocessing.processing_tools import (
    normalize_text,
    write_texts,
    limit_tokens
)


def get_texts(split="train"):

    dataset = load_dataset(
        "tau/commonsense_qa",
        split=split,
        streaming=True
    )

    for sample in dataset:

        question = normalize_text(sample["question"])

        choices = sample["choices"]

        options = "\n".join(
            f"{label}: {text}"
            for label, text in zip(
                choices["label"],
                choices["text"]
            )
        )

        answer = sample.get("answerKey", "")

        text = f"""Question: {question} Options:{options} Answer: {answer}"""

        if question and answer:
            yield text


def add_commonsenseqa(tokenizer):

    train_tokens = int(
        DatasetConfig.TOTAL_TOKENS *
        DatasetConfig.COMMONSENSEQA_RATIO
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
