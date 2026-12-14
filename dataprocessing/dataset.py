import torch
from config import DATA_DIR
from config import EOS_TOKEN
from torch.utils.data import Dataset
from dataprocessing.tinystories import add_tinystories
from dataprocessing.tinyshakespeare import add_tinyshakespeare
from dataprocessing.wikipedia import add_wikipedia
from dataprocessing.cosmopedia import add_cosmopedia
from dataprocessing.math import add_math
from dataprocessing.gsm8k import add_gsm8k
from dataprocessing.commonsense_qa import add_commonsenseqa
from dataprocessing.fineweb import add_fineweb
from dataprocessing.processing_tools import read_documents

import numpy as np
from pathlib import Path
from itertools import islice
from tqdm import tqdm

def prepare_datasets(tokenizer):

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    (DATA_DIR / "train.txt").unlink(missing_ok=True)
    (DATA_DIR / "validation.txt").unlink(missing_ok=True)
    (DATA_DIR / "train.bin").unlink(missing_ok=True)
    (DATA_DIR / "validation.bin").unlink(missing_ok=True)

    add_tinystories(tokenizer)
    add_wikipedia(tokenizer)
    add_cosmopedia(tokenizer)
    add_fineweb(tokenizer)
    add_math(tokenizer)
    add_gsm8k(tokenizer)
    add_commonsenseqa(tokenizer)


class TextDataset(Dataset):

    def __init__(self, path, tokenizer, context_window, max_tokens=None):

        self.context_window = context_window
        path = Path(path)

        eos_id = tokenizer.token_to_id(EOS_TOKEN)

        if eos_id is None:
            raise ValueError("EOS token not found")

        cache_path = path.with_suffix(".bin")

        # Tokenize only if the cache doesn't exist
        if not cache_path.exists():

            print(f"Tokenizing {path} ...")

            temp_path = cache_path.with_suffix(".tmp")

            documents = iter(read_documents(path))
            total_tokens = 0

            with open(temp_path, "wb") as file:

                with tqdm(desc="Tokenizing", unit="docs") as pbar:

                    while True:

                        batch = list(islice(documents, 1024))

                        if not batch:
                            break

                        encodings = tokenizer.encode_batch(batch)

                        tokens = []

                        for encoding in encodings:

                            tokens.extend(encoding.ids)
                            tokens.append(eos_id)

                        if max_tokens is not None:
                            tokens = tokens[:max_tokens - total_tokens]

                        token_array = np.asarray(
                            tokens, dtype=np.uint32
                        )

                        token_array.tofile(file)

                        total_tokens += len(token_array)

                        pbar.update(len(batch))
                        pbar.set_postfix(tokens=total_tokens)

                        if max_tokens is not None:
                            if total_tokens >= max_tokens:
                                break

            temp_path.replace(cache_path)

            print(f"Tokens saved to {cache_path}")

        else:

            print(f"Using cached tokens: {cache_path}")

        num_tokens = cache_path.stat().st_size // 4

        if num_tokens <= context_window:
            raise ValueError("Not enough training tokens")


        self.data = np.memmap(cache_path, dtype=np.uint32,mode="r")

        print(f"Total tokens: {len(self.data):,}")
        print(f"Total sequences: {len(self):,}")

    def __len__(self):

        return (len(self.data) - 1) // self.context_window

    def __getitem__(self, index):

        start = index * self.context_window
        end = start + self.context_window + 1

        tokens = torch.from_numpy(
            self.data[start:end].astype(np.int64)
        )

        x = tokens[:-1]
        y = tokens[1:]

        return x, y