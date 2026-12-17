from pathlib import Path
from tokenizers import Tokenizer, models, trainers
from tokenizers import pre_tokenizers, decoders
from config import VOCAB_SIZE, TOKENIZER_PATH, TrainingConfig, SPECIAL_TOKENS,UNK_TOKEN

from dataprocessing.processing_tools import read_documents
from dataprocessing.dataset import get_data


def train_tokenizer():

    path = Path(TOKENIZER_PATH)

    if path.exists() and not TrainingConfig.FRESH_TOKENIZER:
        return load_tokenizer()

    get_data() #if data is missing for FRESH_DATA is True this will handle
        

    tokenizer = Tokenizer(
        models.BPE(unk_token=UNK_TOKEN)
    )

    tokenizer.pre_tokenizer = pre_tokenizers.Sequence([
        pre_tokenizers.Digits(individual_digits=True),
        pre_tokenizers.ByteLevel(add_prefix_space=False)
    ])

    tokenizer.decoder = decoders.ByteLevel()

    trainer = trainers.BpeTrainer(
        vocab_size=VOCAB_SIZE,
        min_frequency=2,
        show_progress=True,
        special_tokens=SPECIAL_TOKENS,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet()
    )

    files = sorted(Path("data").glob("*/train.txt"))

    if not files:
        raise FileNotFoundError("No training files found.")

    def training_iterator():
        for file in files:
            yield from read_documents(file)

    tokenizer.train_from_iterator(
        training_iterator(),
        trainer=trainer
    )

    path.parent.mkdir(parents=True, exist_ok=True)
    tokenizer.save(str(path))

    print(f"Tokenizer saved to {path}")
    print(f"Vocabulary size: {tokenizer.get_vocab_size()}")

    return tokenizer


def load_tokenizer():

    path = Path(TOKENIZER_PATH)

    if not path.exists():
        raise FileNotFoundError(f"Tokenizer not found: {path}")

    return Tokenizer.from_file(str(path))