import torch
from pathlib import Path
from tokenizers import Tokenizer

from architecture.transformer import LoopedTransformer
from config import ModelConfig

ROOT_DIR = Path(__file__).resolve().parent
ARTIFACTS_DIR = ROOT_DIR / "artifacts"
TOKENIZER_PATH = ARTIFACTS_DIR / "tokenizers" / "tokenizer.json"
MODEL_PATH = ARTIFACTS_DIR / "models" / "looped_on_tinystories.pt"

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_model(model_path):
    
    model = LoopedTransformer(ModelConfig())

    checkpoint = torch.load(model_path, map_location="cpu", weights_only=True)
    state_dict = checkpoint.get("model_state_dict", checkpoint)

    model.load_state_dict(state_dict, strict=True)
    model = model.to(DEVICE)
    model.eval()

    return model


@torch.inference_mode()
def generate(model, tokenizer, prompt, max_new_tokens=300, temperature=0.5, top_k=10):

    if temperature < 0 or top_k < 0 or max_new_tokens < 1:
        raise ValueError("Use temperature >= 0, top_k >= 0 and max_new_tokens >= 1.")

    bos_id = tokenizer.token_to_id("<BOS>")
    eos_id = tokenizer.token_to_id("<EOS>")
    context_window = model.config.context_window

    ids = [bos_id] + tokenizer.encode(prompt, add_special_tokens=False).ids

    for _ in range(max_new_tokens):
        x = torch.tensor(
            [ids[-context_window:]], dtype=torch.long, device=DEVICE
        )

        # The current architecture creates its causal mask internally.
        logits = model(x)[0, -1, :].float()

        if temperature == 0:
            next_id = logits.argmax().item()
        else:
            logits = logits / temperature

            if top_k > 0:
                k = min(top_k, logits.numel())
                values, indices = torch.topk(logits, k)
                probs = torch.softmax(values, dim=-1)
                sampled_index = torch.multinomial(probs, 1)
                next_id = indices[sampled_index].item()
            else:
                probs = torch.softmax(logits, dim=-1)
                next_id = torch.multinomial(probs, 1).item()

        if next_id == eos_id:
            break

        ids.append(next_id)

    return tokenizer.decode(ids[1:], skip_special_tokens=True)


def main():

    model = load_model(MODEL_PATH)
    tokenizer = Tokenizer.from_file(str(TOKENIZER_PATH))

    prompt = input("Enter Prompt: ")

    response = generate(model,tokenizer,prompt)

    print(response)

if __name__ == "__main__":
    main()