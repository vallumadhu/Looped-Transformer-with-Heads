import torch
from array import array
from config import DATA_DIR
from config import EOS_TOKEN
from torch.utils.data import Dataset
from dataprocessing.tinystories import add_tinystories
from dataprocessing.tinyshakespeare import add_tinyshakespeare
from dataprocessing.processing_tools import read_documents


def prepare_datasets():
    
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    (DATA_DIR / "train.txt").unlink(missing_ok=True)
    (DATA_DIR / "validation.txt").unlink(missing_ok=True)

    add_tinyshakespeare()
    add_tinystories()


class TextDataset(Dataset):
    def __init__(self, path, tokenizer, context_window, max_tokens=None):

        self.context_window = context_window
        eos_id = tokenizer.token_to_id(EOS_TOKEN)

        if eos_id is None:
            raise ValueError("EOS token not found")


        tokens = array("I")

        print(f"Tokenizing {path} ...")

        for document in read_documents(path):

            ids = tokenizer.encode(document).ids
            tokens.extend(ids)
            tokens.append(eos_id)

            if max_tokens is not None:
                if len(tokens) >= max_tokens:
                    tokens = tokens[:max_tokens]
                    break

        self.data = torch.frombuffer(tokens, dtype=torch.uint32)

        if len(self.data) <= context_window:
            raise ValueError("Not enough training tokens")

        print(f"Total tokens: {len(self.data):,}")
        print(f"Total sequences: {len(self):,}")

    def __len__(self):

        return (len(self.data) - 1) // self.context_window

    def __getitem__(self, index):

        start = index * self.context_window
        end = start + self.context_window + 1

        tokens = self.data[start:end].long()

        x = tokens[:-1]
        y = tokens[1:]

        return x, y
