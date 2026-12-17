import os
import torch
import numpy as np
import matplotlib.pyplot as plt
from torch import nn
from torch.utils.data import DataLoader


from config import TrainingConfig,ModelConfig,MODEL_DIR,PLOT_DIR,CHECKPOINT_PATH,DATA_DIR
torch.manual_seed(TrainingConfig.SEED)

from architecture.transformer import MODEL
from dataprocessing.dataset import TextDataset
from dataprocessing.tokenizer import train_tokenizer



device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"The model is Training on {device}")

if torch.cuda.is_available():
    print(f"Device Name: {torch.cuda.get_device_name(0)}")
    print(f"Using {torch.cuda.device_count()} GPUs")
    print("VRAM:", round(torch.cuda.get_device_properties(0).total_memory / 1024**3, 2), "GB")


# TOKENIZER
tokenizer = train_tokenizer()

if tokenizer.get_vocab_size() != MODEL.config.vocab_size:
    raise ValueError("Tokenizer and model vocabulary sizes do not match")


# MODEL
MODEL = MODEL.to(device)
if torch.cuda.device_count() > 1:
    MODEL = nn.DataParallel(MODEL)

base_model = MODEL.module if isinstance(MODEL, nn.DataParallel) else MODEL



# DATASET
generator = torch.Generator()

train_dataset = TextDataset(
    tokenizer=tokenizer,
    context_window=ModelConfig.context_window,
    split="train"
)

val_dataset = TextDataset(
    tokenizer=tokenizer,
    context_window=ModelConfig.context_window,
    split="val"
)


# DATALOADER
train_loader = DataLoader(
    train_dataset,
    batch_size=TrainingConfig.BATCH_SIZE,
    generator=generator,
    shuffle=True,
    pin_memory=device.type == "cuda"
)

val_loader = DataLoader(
    val_dataset,
    batch_size=TrainingConfig.BATCH_SIZE,
    shuffle=False,
    pin_memory=device.type == "cuda"
)

print(f"Training sequences: {len(train_dataset):,}")
print(f"Validation sequences: {len(val_dataset):,}")


# OPTIMIZER AND LOSS FUNCTION
criterion = nn.CrossEntropyLoss()

optimizer = torch.optim.AdamW(
    MODEL.parameters(),
    lr=TrainingConfig.LEARNING_RATE,
    weight_decay=TrainingConfig.WEIGHT_DECAY
)

scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
    optimizer,
    mode="min",
    factor=TrainingConfig.SCHEDULER_FACTOR,
    patience=TrainingConfig.SCHEDULER_PATIENCE
)


# MIXED PRECISION
USE_AMP = device.type == "cuda"

scaler = torch.amp.GradScaler("cuda", enabled=USE_AMP)


# TRAINING HISTORY
train_losses = []
val_losses = []
learning_rates = []
val_accuracies = []

best_val_loss = float("inf")
start_epoch = 0
next_step = 0

# LOAD CHECKPOINT
if CHECKPOINT_PATH.exists() and not TrainingConfig.FRESH_MODEL:

    checkpoint = torch.load(CHECKPOINT_PATH, map_location=device, weights_only=True)

    base_model.load_state_dict(checkpoint["model_state_dict"])

    if TrainingConfig.RESET_OPTIMIZER:
        start_epoch = 0
        next_step = 0

        train_losses = []
        val_losses = []
        learning_rates = []
        val_accuracies = []

        best_val_loss = float("inf")

        print("Loaded pretrained model weights")
        print("Optimizer, scheduler and scaler reset")
        print(f"Learning rate: {TrainingConfig.LEARNING_RATE}")

    else:

        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
        scaler.load_state_dict(checkpoint["scaler_state_dict"])

        start_epoch = checkpoint["epoch"] + 1
        next_step = checkpoint["next_step"]

        train_losses = checkpoint["train_losses"]
        val_losses = checkpoint["val_losses"]
        learning_rates = checkpoint["learning_rates"]
        best_val_loss = checkpoint["best_val_loss"]
        val_accuracies = checkpoint.get("val_accuracies", [])

        print(f"Resuming training from epoch {start_epoch + 1}")

    del checkpoint


# PLOTTING
def plot_history():

    epochs = range(1, len(train_losses) + 1)

    plt.figure(figsize=(10, 5))

    plt.plot(epochs, train_losses, label="Training Loss")
    plt.plot(epochs, val_losses, label="Validation Loss")

    plt.xlabel("Epoch")
    plt.ylabel("Cross Entropy Loss")
    plt.title("Training and Validation Loss")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()

    plt.savefig(PLOT_DIR / "loss.png", dpi=200)
    plt.close()

    # Learning rate
    plt.figure(figsize=(10, 5))
    plt.plot(epochs, learning_rates)

    plt.xlabel("Epoch")
    plt.ylabel("Learning Rate")
    plt.title("Learning Rate")
    plt.grid(alpha=0.3)
    plt.tight_layout()

    plt.savefig(PLOT_DIR / "learning_rate.png", dpi=200)
    plt.close()


def save_checkpoint(epoch, next_step):

    checkpoint = {
        "epoch": epoch,
        "next_step": next_step,

        "model_state_dict": base_model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict(),
        "scaler_state_dict": scaler.state_dict(),

        "train_losses": train_losses,
        "val_losses": val_losses,
        "learning_rates": learning_rates,
        "val_accuracies": val_accuracies,
        "best_val_loss": best_val_loss,
    }

    temp_path = CHECKPOINT_PATH.with_suffix(".tmp")

    torch.save(checkpoint, temp_path)
    os.replace(temp_path, CHECKPOINT_PATH)

    print(f"Checkpoint saved!")
    


# TRAINING LOOP

def train():
    global best_val_loss

    for epoch in range(start_epoch, TrainingConfig.EPOCHS):

        MODEL.train()

        running_loss = 0.0
        total_tokens = 0

        current_lr = optimizer.param_groups[0]["lr"]

        for step, (x, y) in enumerate(train_loader):

            if epoch == start_epoch and step < next_step:
                continue

            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)

            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=USE_AMP):

                logits = MODEL(x)

                loss = criterion(logits.reshape(-1, logits.size(-1)), y.reshape(-1))


            scaler.scale(loss).backward()

            # Gradient clipping
            scaler.unscale_(optimizer)

            torch.nn.utils.clip_grad_norm_(
                MODEL.parameters(),
                max_norm=1.0
            )

            scaler.step(optimizer)
            scaler.update()

            num_tokens = y.numel()
            running_loss += loss.item() * num_tokens
            total_tokens += num_tokens

            if step % TrainingConfig.CHECKPOINTING_INTERVAL == 0:

                save_checkpoint(epoch, step + 1)

                print(
                    f"Epoch [{epoch + 1}/{TrainingConfig.EPOCHS}] "
                    f"Step [{step + 1}/{len(train_loader)}] "
                    f"Loss: {loss.item():.6f} "
                    f"Avg Loss: {running_loss / total_tokens:.6f}"
                )

                

        train_loss = running_loss / total_tokens


        # VALIDATION
        MODEL.eval()

        running_val_loss = 0.0
        total_val_tokens = 0
        correct_tokens = 0

        with torch.inference_mode():

            for x, y in val_loader:

                x = x.to(device, non_blocking=True)
                y = y.to(device, non_blocking=True)

                with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=USE_AMP):

                    logits = MODEL(x)

                    loss = criterion(logits.reshape(-1, logits.size(-1)), y.reshape(-1))

                num_tokens = y.numel()

                running_val_loss += loss.item() * num_tokens
                total_val_tokens += num_tokens
                predictions = logits.argmax(dim=-1)

                correct_tokens += (
                    (predictions == y).sum().item()
                    )

        val_loss = running_val_loss / total_val_tokens
        val_accuracy = (
            correct_tokens / total_val_tokens
                ) * 100
        val_perplexity = np.exp(val_loss)


        # UPDATE HISTORY
        train_losses.append(train_loss)
        val_losses.append(val_loss)
        val_accuracies.append(val_accuracy)
        learning_rates.append(current_lr)
        scheduler.step(val_loss)

        print("-" * 70)

        print(
            f"Epoch [{epoch + 1}/{TrainingConfig.EPOCHS}] "
            f"Train Loss: {train_loss:.6f} | "
            f"Val Loss: {val_loss:.6f} | "
            f"Perplexity: {val_perplexity:.4f} | "
            f"Accuracy: {val_accuracy:.2f}% | "
            f"LR: {current_lr:.8f}"
            )

        # SAVE BEST MODEL
        if val_loss < best_val_loss:

            best_val_loss = val_loss

            torch.save(
                base_model.state_dict(),
                MODEL_DIR / "best_model.pt"
            )

            print("Best model saved.")


        # SAVE CHECKPOINT
        checkpoint = {
        "epoch": epoch,
        "model_state_dict": base_model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict(),
        "scaler_state_dict": scaler.state_dict(),
        "train_losses": train_losses,
        "val_losses": val_losses,
        "val_accuracies": val_accuracies,
        "learning_rates": learning_rates,
        "best_val_loss": best_val_loss
}

        temp_path = CHECKPOINT_PATH.with_suffix(".tmp")

        torch.save(checkpoint, temp_path)

        temp_path.replace(CHECKPOINT_PATH)

        print("Checkpoint saved.")


        # UPDATE PLOTS

        plot_history()
        
        print("-" * 70)


    # SAVE FINAL MODEL

    torch.save(
        base_model.state_dict(),
        MODEL_DIR / "final_model.pt"
    )

    print("Training completed.")
    print(f"Best validation loss: {best_val_loss:.6f}")


if __name__ == "__main__":
    train()