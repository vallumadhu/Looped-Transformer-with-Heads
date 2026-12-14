from tokenizers import Tokenizer
from tokenizers.models import BPE
from tokenizers.trainers import BpeTrainer
from tokenizers.pre_tokenizers import ByteLevel as ByteLevelPreTokenizer
from tokenizers.decoders import ByteLevel as ByteLevelDecoder
from config import TRAIN_PATH, VALIDATION_PATH
from dataprocessing.dataset import TextDataset, prepare_datasets
from config import TRAIN_PATH,TOKENIZER_PATH,VOCAB_SIZE,MIN_FREQUENCY,SPECIAL_TOKENS,UNK_TOKEN,TrainingConfig


def train_tokenizer():

    if not TrainingConfig.FRESH_TOKENIZER:

        tokenizer = load_tokenizer()

        if (not TRAIN_PATH.exists() or not VALIDATION_PATH.exists() or TrainingConfig.FRESH_DATA):
            prepare_datasets(tokenizer)

        return tokenizer

    # Prepare data using existing reference tokenizer (while preparing dataset tokenizer is only used to count no of tokens so nothing much to worry)
    if (not TRAIN_PATH.exists() or not VALIDATION_PATH.exists() or TrainingConfig.FRESH_DATA):
        prepare_datasets(load_tokenizer())

    tokenizer = Tokenizer(BPE(unk_token=UNK_TOKEN))

    tokenizer = Tokenizer(BPE(unk_token=UNK_TOKEN))

    tokenizer.pre_tokenizer = ByteLevelPreTokenizer(
        add_prefix_space=False
    )

    tokenizer.decoder = ByteLevelDecoder()

    trainer = BpeTrainer(
        vocab_size=VOCAB_SIZE,
        min_frequency=MIN_FREQUENCY,
        special_tokens=SPECIAL_TOKENS,
        initial_alphabet=ByteLevelPreTokenizer.alphabet()
    )

    tokenizer.train(
        files=[str(TRAIN_PATH)],
        trainer=trainer
    )

    TOKENIZER_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    tokenizer.save(str(TOKENIZER_PATH))

    print("Vocabulary size:", tokenizer.get_vocab_size())
    print("Tokenizer saved at:", TOKENIZER_PATH)

    return tokenizer


def load_tokenizer():
    return Tokenizer.from_file(str(TOKENIZER_PATH))