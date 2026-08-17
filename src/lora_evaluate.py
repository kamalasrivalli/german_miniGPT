import json
import math
import torch

from datasets import Dataset
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
)

from peft import PeftModel


# ============================================================
# CONFIGURATION
# ============================================================

MODEL_NAME = "Qwen/Qwen2.5-0.5B-Instruct"
LORA_PATH = "german_tutor_qwen_lora_FINAL"
DATA_PATH = "data/german_tutor_FINAL.jsonl"

MAX_LENGTH = 256

DEVICE = (
    "mps"
    if torch.backends.mps.is_available()
    else "cpu"
)


# ============================================================
# LOAD DATASET
# ============================================================

print("Loading dataset...")

with open(DATA_PATH, "r", encoding="utf-8") as f:
    examples = [
        json.loads(line)
        for line in f
        if line.strip()
    ]

dataset = Dataset.from_list(examples)

# EXACT SAME SPLIT USED DURING LoRA TRAINING
split = dataset.train_test_split(
    test_size=0.2,
    seed=42,
)

val_dataset = split["test"]

print(f"Total examples      : {len(dataset)}")
print(f"Held-out examples   : {len(val_dataset)}")


# ============================================================
# TOKENIZER
# ============================================================

print("\nLoading tokenizer...")

tokenizer = AutoTokenizer.from_pretrained(
    MODEL_NAME
)


# ============================================================
# FORMAT VALIDATION DATA
# ============================================================

def prepare_example(example):

    messages = [
        {
            "role": "user",
            "content": example["instruction"],
        },
        {
            "role": "assistant",
            "content": example["response"],
        },
    ]

    text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=False,
    )

    tokens = tokenizer(
        text,
        truncation=True,
        max_length=MAX_LENGTH,
    )

    return {
        "input_ids": tokens["input_ids"],
        "attention_mask": tokens["attention_mask"],
    }


val_dataset = val_dataset.map(
    prepare_example,
    remove_columns=val_dataset.column_names,
)


# ============================================================
# LOAD BASE MODEL
# ============================================================

print("\nLoading Base Qwen...")

base_model = AutoModelForCausalLM.from_pretrained(
    MODEL_NAME,
    torch_dtype=torch.float32,
).to(DEVICE)

base_model.eval()


# ============================================================
# LOAD LoRA MODEL
# ============================================================

print("Loading LoRA Qwen...")

lora_base = AutoModelForCausalLM.from_pretrained(
    MODEL_NAME,
    torch_dtype=torch.float32,
).to(DEVICE)

lora_model = PeftModel.from_pretrained(
    lora_base,
    LORA_PATH,
).to(DEVICE)

lora_model.eval()


# ============================================================
# VALIDATION LOSS
# ============================================================

def evaluate_loss(model):

    total_loss = 0.0
    total_tokens = 0

    for example in val_dataset:

        input_ids = torch.tensor(
            [example["input_ids"]],
            dtype=torch.long,
            device=DEVICE,
        )

        attention_mask = torch.tensor(
            [example["attention_mask"]],
            dtype=torch.long,
            device=DEVICE,
        )

        labels = input_ids.clone()

        with torch.no_grad():

            outputs = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                labels=labels,
            )

        tokens = attention_mask.sum().item()

        total_loss += (
            outputs.loss.item() * tokens
        )

        total_tokens += tokens

    return total_loss / total_tokens


# ============================================================
# BASE EVALUATION
# ============================================================

print("\n" + "=" * 70)
print("BASE QWEN — HELD-OUT VALIDATION")
print("=" * 70)

base_loss = evaluate_loss(base_model)

base_perplexity = math.exp(base_loss)

print(f"\nBase validation loss : {base_loss:.4f}")
print(f"Base perplexity      : {base_perplexity:.2f}")


# ============================================================
# LORA EVALUATION
# ============================================================

print("\n" + "=" * 70)
print("LoRA QWEN — HELD-OUT VALIDATION")
print("=" * 70)

lora_loss = evaluate_loss(lora_model)

lora_perplexity = math.exp(lora_loss)

print(f"\nLoRA validation loss : {lora_loss:.4f}")
print(f"LoRA perplexity      : {lora_perplexity:.2f}")


# ============================================================
# FINAL COMPARISON
# ============================================================

loss_improvement = (
    (base_loss - lora_loss)
    / base_loss
) * 100


print("\n" + "=" * 70)
print("FINAL LoRA EVALUATION")
print("=" * 70)

print(f"\nHeld-out examples   : {len(val_dataset)}")

print(f"\nBase Qwen loss      : {base_loss:.4f}")
print(f"LoRA Qwen loss      : {lora_loss:.4f}")

print(f"\nBase perplexity     : {base_perplexity:.2f}")
print(f"LoRA perplexity     : {lora_perplexity:.2f}")

print(
    f"\nValidation loss improvement: "
    f"{loss_improvement:+.2f}%"
)

if lora_loss < base_loss:
    print("\nRESULT: LoRA learned the German tutor training distribution.")

elif lora_loss == base_loss:
    print("\nRESULT: No measurable improvement.")

else:
    print("\nRESULT: LoRA did not improve held-out loss.")