import re
import hashlib
from pathlib import Path
from tqdm import tqdm
from config import EOS_TOKEN,DatasetConfig


def normalize_text(text):
    # Normalize line endings while preserving formatting
    text = text.replace("\r\n", "\n")
    text = text.replace("\r", "\n")

    return text.strip()


def write_texts(texts, path, append=False):

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    mode = "a" if append else "w"

    count = 0

    with open(path, mode, encoding="utf-8") as file:

        for text in tqdm(texts, desc=path.name, unit="docs"):

            text = text.strip()

            if not text:
                continue

            file.write(text)
            file.write(f"\n{EOS_TOKEN}\n")

            count += 1

    print(f"Written {count} documents to {path}")

    return count

def read_documents(path):

    document = []

    with open(path, "r", encoding="utf-8") as file:

        for line in file:

            if line.strip() == EOS_TOKEN:

                text = "".join(document).strip()

                if text:
                    yield text

                document = []

            else:
                document.append(line)

        if document:
            yield "".join(document).strip()


def limit_tokens(texts, tokenizer, max_tokens):

    total_tokens = 0

    for text in texts:

        # +1 for the EOS token
        num_tokens = len(tokenizer.encode(text).ids) + 1

        if total_tokens + num_tokens > max_tokens:
            break

        total_tokens += num_tokens

        yield text

    print(f"Collected {total_tokens:,} / {max_tokens:,} tokens")




def split_documents(dataset, split="train"):

    if split not in ("train", "validation"):
        raise ValueError(f"Invalid split: {split}")

    for sample in dataset:

        text = normalize_text(sample["text"])

        if not text:
            continue

        hash_value = int.from_bytes(hashlib.blake2b(text.encode("utf-8"), digest_size=8).digest(), byteorder="big")

        is_validation = (hash_value / (2**64) < DatasetConfig.VALIDATION_RATIO)

        if split == "validation" and is_validation:
            yield text

        elif split == "train" and not is_validation:
            yield text