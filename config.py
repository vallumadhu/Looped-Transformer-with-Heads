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
VOCAB_SIZE = 32768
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


MODEL_NAME = "Looped_v2_97M"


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

    vocab_size: int = VOCAB_SIZE
    embedding_dim: int = 768
    attention_heads: int = 12
    context_window: int = 1024

    max_loops: int = 8
    default_loops: int = 4
    train_loops: tuple[int, ...] = (2, 4, 4, 6, 6, 8, 8, 8) # if loop is 8 then 2,4,6 will anyways be trained but for 2 adapters of 4,6,8 won't be updated that's why I feel it's better to have 8's representation more

    num_loop_blocks: int = 3
    adapter_rank: int = 128

    ffn_multiplier: float = 8 / 3

    dropout: float = 0.1
    pad_idx: int = 0

    @property
    def ffn_hidden_dim(self):
        return int(self.embedding_dim * self.ffn_multiplier)


@dataclass
class TrainingConfig:
    SEED = 42

    EPOCHS = 5
    BATCH_SIZE = 8
    LEARNING_RATE = 3e-4
    WEIGHT_DECAY = 0.01
    SCHEDULER_PATIENCE = 10
    SCHEDULER_FACTOR = 0.5

    FRESH_DATA = False
    FRESH_TOKENIZER = False
    FRESH_MODEL = False
    RESET_OPTIMIZER = False # When new data is introduced to pre existing model
    CHECKPOINTING_INTERVAL = 1000