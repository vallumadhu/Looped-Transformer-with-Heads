from pathlib import Path
from dataclasses import dataclass

# Directory paths
IS_KAGGLE = Path("/kaggle/working").exists()
ROOT_DIR = (
    Path("/kaggle/working/looped_transformer")
    if IS_KAGGLE
    else Path(__file__).resolve().parent
)

DATA_DIR = ROOT_DIR / "data"
PLOT_DIR = ROOT_DIR / "plots"
ARTIFACTS_DIR = ROOT_DIR / "artifacts"
TOKENIZER_DIR = ARTIFACTS_DIR / "tokenizers"
TRAIN_PATH = DATA_DIR / "train.txt"
VALIDATION_PATH = DATA_DIR / "validation.txt"



# Tokenizer configuration
TOKENIZER_PATH = TOKENIZER_DIR / "tokenizer.json"
VOCAB_SIZE = 8192
MIN_FREQUENCY = 2

# Special tokens
PAD_TOKEN = "<PAD>"
UNK_TOKEN = "<UNK>"
BOS_TOKEN = "<BOS>"
EOS_TOKEN = "<EOS>"

# Reserved for future post-training
SYSTEM_TOKEN = "<SYSTEM>"
USER_TOKEN = "<USER>"
ASSISTANT_TOKEN = "<ASSISTANT>"

SPECIAL_TOKENS = [
    PAD_TOKEN,
    UNK_TOKEN,
    BOS_TOKEN,
    EOS_TOKEN,
    SYSTEM_TOKEN,
    USER_TOKEN,
    ASSISTANT_TOKEN
]


MODEL_NAME = "Looped_v1"


CHECKPOINT_DIR = ARTIFACTS_DIR / "checkpoints"
MODEL_DIR = ARTIFACTS_DIR / "models"

CHECKPOINT_PATH = CHECKPOINT_DIR / f"{MODEL_NAME}.pt"
BEST_MODEL_PATH = MODEL_DIR / f"{MODEL_NAME}_best.pt"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
PLOT_DIR.mkdir(parents=True, exist_ok=True)
CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
DATA_DIR.mkdir(parents=True, exist_ok=True)
TOKENIZER_DIR.mkdir(parents=True, exist_ok=True)


@dataclass
class ModelConfig:

    architecture_version: int = 1

    vocab_size: int = VOCAB_SIZE
    embedding_dim: int = 256
    attention_heads: int = 4
    context_window: int = 512

    num_loops: int = 6
    adapter_rank: int = 32
    ffn_multiplier: int = 4

    dropout: float = 0.1
    pad_idx: int = 0


@dataclass
class TrainingConfig:
    SEED = 42

    EPOCHS = 40
    BATCH_SIZE = 128

    LEARNING_RATE = 3e-4
    WEIGHT_DECAY = 0.01
    SCHEDULER_PATIENCE = 10
    SCHEDULER_FACTOR = 0.5

    FRESH_DATA = False
    FRESH_TOKENIZER = False
    FRESH_MODEL = False


@dataclass
class DatasetConfig:

    TOTAL_TOKENS = 500_000_000
    VALIDATION_RATIO = 0.01

    TINYSTORIES_RATIO = 0.10
    WIKIPEDIA_RATIO = 0.30
    COSMOPEDIA_RATIO = 0.30
    FINEWEB_RATIO = 0.27

    GSM8K_RATIO = 0.001
    MATH_RATIO = 0.0286
    COMMONSENSEQA_RATIO = 0.0004