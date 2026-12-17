import hashlib
from config import EOS_TOKEN
from pathlib import Path
from ftfy import fix_text
from tqdm import tqdm

def normalize_text(text):

    text = fix_text(text)

    # Repair remaining truncated quotation marks
    text = text.replace("â€", '"')

    # Normalize line endings
    text = text.replace("\r\n", "\n")
    text = text.replace("\r", "\n")

    return text.strip()

def split_documents(dataset, split="train", val_percent=1):

    for sample in dataset:
        text = sample["text"].strip()

        if not text:
            continue

        hash_value = int.from_bytes(
            hashlib.blake2b(
                text.encode("utf-8"),
                digest_size=8
            ).digest(),
            byteorder="big"
        )

        is_validation = (hash_value % 100) < val_percent

        if split == "validation" and is_validation:
            yield text

        elif split == "train" and not is_validation:
            yield text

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