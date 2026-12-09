from datasets import load_dataset

from config import DATA_DIR
from dataprocessing.processing_tools import normalize_text, write_texts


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


def add_tinystories():

    write_texts(
        texts=get_texts("train"),
        path=DATA_DIR / "train.txt",
        append=True
    )

    write_texts(
        texts=get_texts("validation"),
        path=DATA_DIR / "validation.txt",
        append=True
    )