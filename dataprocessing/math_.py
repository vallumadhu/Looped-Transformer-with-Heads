import random
from datasets import load_dataset
from dataprocessing.processing_tools import normalize_text
from datasets import IterableDataset


def orca_math_pipeline():
    dataset = load_dataset(
        "microsoft/orca-math-word-problems-200k",
        split="train",
        streaming=True
    )

    dataset = dataset.filter(
        lambda x: (
            5 <= len(x["question"].split()) <= 150
            and 5 <= len(x["answer"].split()) <= 300
            and "http" not in x["question"].lower()
            and "http" not in x["answer"].lower()
        )
    )

    dataset = dataset.shuffle(
        seed=42,
        buffer_size=10_000
    )

    dataset = dataset.map(
        lambda x: {
            "text": (
                f"Question: {normalize_text(x['question'])}\n"
                f"Solution: {normalize_text(x['answer'])}"
            )
        },
        remove_columns=["question", "answer"]
    )

    return dataset



def arithmetic_pipeline(num_samples=500_000, seed=42):

    def generate():
        rng = random.Random(seed)

        for _ in range(num_samples):
            op = rng.choice(["+", "-", "*", "/"])

            a = rng.randint(1, 999)
            b = rng.randint(1, 999)

            if op == "+":
                result = a + b

            elif op == "-":
                a, b = max(a, b), min(a, b)
                result = a - b

            elif op == "*":
                b = rng.randint(1, 99)
                result = a * b

            else:
                b = rng.randint(1, 99)
                result = a
                a = result * b

            yield {"text": f"{a} {op} {b} = {result}"}

    return IterableDataset.from_generator(generate)