from config import DATA_DIR
from urllib.request import urlopen
from dataprocessing.processing_tools import normalize_text, write_texts


URL = (
    "https://raw.githubusercontent.com/karpathy/"
    "char-rnn/master/data/tinyshakespeare/input.txt"
)


def add_tinyshakespeare():

    with urlopen(URL, timeout=60) as response:
        text = response.read().decode("utf-8")

    text = normalize_text(text)


    split_idx = int(len(text) * 0.9)

    boundary = text.find("\n\n", split_idx)

    if boundary != -1:
        split_idx = boundary

    train_text = text[:split_idx]
    val_text = text[split_idx:]

    write_texts(
        texts=[train_text],
        path=DATA_DIR / "train.txt",
        append=True
    )

    write_texts(
        texts=[val_text],
        path=DATA_DIR / "validation.txt",
        append=True
    )