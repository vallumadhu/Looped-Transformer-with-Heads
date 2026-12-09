import re
from pathlib import Path
from tqdm import tqdm
from config import EOS_TOKEN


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