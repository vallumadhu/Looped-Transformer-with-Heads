from datasets import load_dataset
from dataprocessing.processing_tools import normalize_text


def fineweb_edu_pipeline():
    dataset = load_dataset(
        "aynetdia/fineweb-edu-score-4-dedup",
        split="train",
        streaming=True
    )

    dataset = dataset.filter(
        lambda x: (
            150 <= x["token_count"] <= 1500
            and x["score"] >= 4.0
            and x["language_score"] >= 0.95
        )
    )
    
    dataset = dataset.select_columns(["text"])

    dataset = dataset.shuffle(
        seed=42,
        buffer_size=10_000
    )

    dataset = dataset.take(1_000_000)

    dataset = dataset.map(
        lambda x: {"text": normalize_text(x["text"])}
    )

    return dataset


def wiki_passages_pipeline():
    dataset = load_dataset(
        "vocab-transformers/wiki-en-passages-20210101",
        split="train",
        streaming=True
    )

    dataset = dataset.filter(
        lambda x: (
            40 <= len(x["text"].split()) <= 500
            and x["langs"] >= 10 #Favor internationally recognized subjects
            and x["views"] >= 100 #Favor popular articles
            and not x["title"].lower().startswith("list of") # I don't want tables or lists
            and "http" not in x["text"].lower()  # I don't want links
        )
    )

    dataset = dataset.select_columns(["text"])

    dataset = dataset.shuffle(
        seed=42,
        buffer_size=10_000
    )

    dataset = dataset.take(1_000_000)

    dataset = dataset.map(
        lambda x: {"text": normalize_text(x["text"])}
    )

    return dataset