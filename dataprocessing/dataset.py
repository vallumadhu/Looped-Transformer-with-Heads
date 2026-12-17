from pathlib import Path
from dataprocessing.math_ import arithmetic_pipeline,orca_math_pipeline
from dataprocessing.grammar import tinystories_pipeline
from dataprocessing.factual import wiki_passages_pipeline, fineweb_edu_pipeline
from dataprocessing.processing_tools import split_documents,read_documents,write_texts
from config import TrainingConfig,DATA_DIR, EOS_TOKEN

import torch
import numpy as np
from itertools import islice
from torch.utils.data import Dataset
from tqdm import tqdm

def get_data():

    data_dir = Path(DATA_DIR)

    names = ["arithmetic", "math", "grammar", "wiki", "fineweb"]

    if TrainingConfig.FRESH_DATA:

        # Remove old datasets
        for name in names:
            (data_dir / name / "train.txt").unlink(missing_ok=True)
            (data_dir / name / "val.txt").unlink(missing_ok=True)

        # Remove old tokenized caches
        (data_dir / "train.bin").unlink(missing_ok=True)
        (data_dir / "val.bin").unlink(missing_ok=True)

        datasets = {
            "arithmetic": arithmetic_pipeline(),
            "math": orca_math_pipeline(),
            "grammar": tinystories_pipeline(),
            "wiki": wiki_passages_pipeline(),
            "fineweb": fineweb_edu_pipeline()
        }

        for name, ds in datasets.items():

            train_ds = split_documents(ds, split="train")
            val_ds = split_documents(ds, split="validation")

            write_texts(train_ds, data_dir / name / "train.txt")
            write_texts(val_ds, data_dir / name / "val.txt")

    train_ds = {
        name: read_documents(data_dir / name / "train.txt")
        for name in names
    }

    val_ds = {
        name: read_documents(data_dir / name / "val.txt")
        for name in names
    }

    return train_ds, val_ds

class TextDataset(Dataset):

    def __init__(self, tokenizer, context_window, split="train"):

        self.context_window = context_window

        eos_id = tokenizer.token_to_id(EOS_TOKEN)

        datasets = ["arithmetic", "math", "grammar", "wiki", "fineweb"]

        cache_path = Path(DATA_DIR) / f"{split}.bin"

        if not cache_path.exists():

            temp_path = cache_path.with_suffix(".tmp")

            total_tokens = 0

            with open(temp_path, "wb") as file:

                for name in datasets:

                    path = Path(DATA_DIR) / name / f"{split}.txt"

                    documents = iter(read_documents(path))

                    with tqdm(desc=f"Tokenizing {name}", unit="docs") as pbar:

                        while True:

                            batch = list(islice(documents, 1024))

                            if not batch:
                                break

                            encodings = tokenizer.encode_batch(batch)

                            tokens = []

                            for encoding in encodings:

                                tokens.extend(encoding.ids)
                                tokens.append(eos_id)

                            token_array = np.asarray(tokens, dtype=np.uint16)

                            token_array.tofile(file)

                            total_tokens += len(token_array)

                            pbar.update(len(batch))
                            pbar.set_postfix(tokens=total_tokens)

            temp_path.replace(cache_path)

            print(f"Tokens saved to {cache_path}")

        else:

            print(f"Using cached tokens: {cache_path}")

        self.data = np.memmap(cache_path, dtype=np.uint16, mode="r")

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