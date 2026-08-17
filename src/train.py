import math

import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from tokenizers import Tokenizer
from tqdm import tqdm

from gpt import GPT


# ============================================================
# Configuration
# ============================================================

TOKENIZER_PATH = "tokenizer.json"
CORPUS_PATH = "german_corpus.txt"
MODEL_PATH = "german_gpt.pt"

SEQ_LEN = 512
BATCH_SIZE = 4

EPOCHS = 5

LEARNING_RATE = 3e-4
MIN_LR = 3e-5

WARMUP_STEPS = 200

WEIGHT_DECAY = 0.1
GRAD_CLIP = 1.0

DEVICE = (
    "mps"
    if torch.backends.mps.is_available()
    else "cpu"
)


# ============================================================
# Dataset
# ============================================================

class LanguageModelDataset(Dataset):

    def __init__(self, tokens, seq_len):
        self.tokens = torch.tensor(
            tokens,
            dtype=torch.long
        )
        self.seq_len = seq_len

    def __len__(self):
        return (len(self.tokens) - 1) // self.seq_len

    def __getitem__(self, idx):

        start = idx * self.seq_len

        x = self.tokens[
            start:start + self.seq_len
        ]

        y = self.tokens[
            start + 1:start + self.seq_len + 1
        ]

        return x, y


# ============================================================
# Learning-rate schedule
# ============================================================

def get_lr(step, total_steps):

    if step < WARMUP_STEPS:

        return LEARNING_RATE * (
            (step + 1) / WARMUP_STEPS
        )

    progress = (
        step - WARMUP_STEPS
    ) / (
        total_steps - WARMUP_STEPS
    )

    progress = min(
        max(progress, 0.0),
        1.0
    )

    cosine = 0.5 * (
        1.0 + math.cos(
            math.pi * progress
        )
    )

    return (
        MIN_LR
        + cosine * (
            LEARNING_RATE - MIN_LR
        )
    )


# ============================================================
# Load tokenizer
# ============================================================

print("Loading tokenizer...")

tokenizer = Tokenizer.from_file(
    TOKENIZER_PATH
)


# ============================================================
# Load corpus
# ============================================================

print("Loading German corpus...")

with open(
    CORPUS_PATH,
    "r",
    encoding="utf-8"
) as f:
    text = f.read()


# ============================================================
# Tokenize
# ============================================================

print("Tokenizing corpus...")

tokens = tokenizer.encode(text).ids

print(
    f"Total tokens: {len(tokens):,}"
)


# ============================================================
# Train / validation split
# ============================================================

split = int(
    len(tokens) * 0.9
)

train_tokens = tokens[:split]
val_tokens = tokens[split:]


train_dataset = LanguageModelDataset(
    train_tokens,
    SEQ_LEN
)

val_dataset = LanguageModelDataset(
    val_tokens,
    SEQ_LEN
)


train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True
)

val_loader = DataLoader(
    val_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False
)


print(
    f"Training sequences: "
    f"{len(train_dataset):,}"
)

print(
    f"Validation sequences: "
    f"{len(val_dataset):,}"
)


# ============================================================
# Model
# ============================================================

print("Creating GPT...")

model = GPT().to(DEVICE)

parameters = sum(
    p.numel()
    for p in model.parameters()
)

print(
    f"Parameters: {parameters:,}"
)

print(
    f"Device: {DEVICE}"
)


# ============================================================
# Optimizer
# ============================================================

optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=LEARNING_RATE,
    betas=(0.9, 0.95),
    weight_decay=WEIGHT_DECAY
)


# ============================================================
# Training configuration
# ============================================================

total_steps = (
    EPOCHS * len(train_loader)
)

global_step = 0

best_val_loss = float("inf")


# ============================================================
# Training
# ============================================================

for epoch in range(EPOCHS):

    model.train()

    total_train_loss = 0.0

    progress = tqdm(
        train_loader,
        desc=f"Epoch {epoch + 1}/{EPOCHS}"
    )

    for x, y in progress:

        x = x.to(DEVICE)
        y = y.to(DEVICE)

        # ----------------------------------------------------
        # Learning rate
        # ----------------------------------------------------

        lr = get_lr(
            global_step,
            total_steps
        )

        for param_group in optimizer.param_groups:
            param_group["lr"] = lr


        # ----------------------------------------------------
        # Forward
        # ----------------------------------------------------

        optimizer.zero_grad(
            set_to_none=True
        )

        logits = model(x)


        # ----------------------------------------------------
        # Loss
        # ----------------------------------------------------

        loss = F.cross_entropy(
            logits.reshape(
                -1,
                logits.size(-1)
            ),
            y.reshape(-1)
        )


        # ----------------------------------------------------
        # Backward
        # ----------------------------------------------------

        loss.backward()


        # ----------------------------------------------------
        # Gradient clipping
        # ----------------------------------------------------

        torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            GRAD_CLIP
        )


        # ----------------------------------------------------
        # Optimizer update
        # ----------------------------------------------------

        optimizer.step()


        # ----------------------------------------------------
        # Tracking
        # ----------------------------------------------------

        total_train_loss += loss.item()

        global_step += 1

        progress.set_postfix(
            loss=f"{loss.item():.4f}",
            lr=f"{lr:.2e}"
        )


    # ========================================================
    # Training loss
    # ========================================================

    train_loss = (
        total_train_loss
        / len(train_loader)
    )


    # ========================================================
    # Validation
    # ========================================================

    model.eval()

    total_val_loss = 0.0

    with torch.no_grad():

        for x, y in val_loader:

            x = x.to(DEVICE)
            y = y.to(DEVICE)

            logits = model(x)

            loss = F.cross_entropy(
                logits.reshape(
                    -1,
                    logits.size(-1)
                ),
                y.reshape(-1)
            )

            total_val_loss += loss.item()


    val_loss = (
        total_val_loss
        / len(val_loader)
    )

    perplexity = math.exp(
        min(val_loss, 20)
    )


    # ========================================================
    # Results
    # ========================================================

    print()
    print("=" * 60)

    print(
        f"Epoch {epoch + 1}/{EPOCHS}"
    )

    print(
        f"Train loss: "
        f"{train_loss:.4f}"
    )

    print(
        f"Validation loss: "
        f"{val_loss:.4f}"
    )

    print(
        f"Validation perplexity: "
        f"{perplexity:.2f}"
    )

    print("=" * 60)


    # ========================================================
    # Save best checkpoint
    # ========================================================

    if val_loss < best_val_loss:

        best_val_loss = val_loss

        torch.save(
            model.state_dict(),
            MODEL_PATH
        )

        print(
            "Best model saved."
        )


# ============================================================
# Finished
# ============================================================

print()
print("Training complete.")

print(
    f"Best validation loss: "
    f"{best_val_loss:.4f}"
)

print(
    f"Model saved to {MODEL_PATH}"
)