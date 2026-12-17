from datasets import load_dataset
from dataprocessing.processing_tools import normalize_text


def tinystories_pipeline():

    dataset = load_dataset(
        "roneneldan/TinyStories",
        split="train",
        streaming=True
    )

    dataset = dataset.filter(
        lambda x: (
            50 <= len(x["text"].split()) <= 600
        )
    )

    dataset = dataset.select_columns(["text"])

    dataset = dataset.shuffle(
        seed=42,
        buffer_size=10_000
    )

    dataset = dataset.map(
        lambda x: {"text": normalize_text(x["text"])}
    )

    return dataset