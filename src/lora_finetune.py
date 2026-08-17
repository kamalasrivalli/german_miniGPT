import json
import torch

from datasets import Dataset

from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    TrainingArguments,
    Trainer,
    DataCollatorForLanguageModeling,
)

from peft import (
    LoraConfig,
    get_peft_model,
)


# ============================================================
# CONFIGURATION
# ============================================================

MODEL_NAME = "Qwen/Qwen2.5-0.5B-Instruct"

DATA_PATH = "data/german_tutor_FINAL.jsonl"

OUTPUT_DIR = "german_tutor_qwen_lora_FINAL"

MAX_LENGTH = 256

DEVICE = (
    "mps"
    if torch.backends.mps.is_available()
    else "cpu"
)


# ============================================================
# LOAD DATASET
# ============================================================

print("Loading clean German tutor dataset...")

with open(DATA_PATH, "r", encoding="utf-8") as f:

    examples = [
        json.loads(line)
        for line in f
        if line.strip()
    ]

print(f"Total examples: {len(examples)}")


dataset = Dataset.from_list(examples)


# ============================================================
# TRAIN / VALIDATION SPLIT
# ============================================================

split = dataset.train_test_split(
    test_size=0.2,
    seed=42,
)

train_dataset = split["train"]
val_dataset = split["test"]

print(f"Training examples: {len(train_dataset)}")
print(f"Held-out examples: {len(val_dataset)}")


# ============================================================
# TOKENIZER
# ============================================================

print("\nLoading tokenizer...")

tokenizer = AutoTokenizer.from_pretrained(
    MODEL_NAME
)


# ============================================================
# BASE MODEL
# ============================================================

print("\nLoading Qwen2.5-0.5B-Instruct...")

model = AutoModelForCausalLM.from_pretrained(
    MODEL_NAME,
    torch_dtype=torch.float32,
).to(DEVICE)


# ============================================================
# LoRA CONFIGURATION
# ============================================================

print("\nApplying LoRA...")

lora_config = LoraConfig(

    r=8,

    lora_alpha=16,

    lora_dropout=0.05,

    target_modules=[
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
    ],

    bias="none",

    task_type="CAUSAL_LM",
)


model = get_peft_model(
    model,
    lora_config,
)


print("\nTrainable parameters:")

model.print_trainable_parameters()


# ============================================================
# FORMAT DATA AS QWEN CHAT
# ============================================================

def format_example(example):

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

    return {
        "text": text
    }


print("\nFormatting training data...")

train_dataset = train_dataset.map(
    format_example
)

val_dataset = val_dataset.map(
    format_example
)


# ============================================================
# TOKENIZATION
# ============================================================

def tokenize(example):

    return tokenizer(
        example["text"],
        truncation=True,
        max_length=MAX_LENGTH,
    )


print("\nTokenizing...")

train_dataset = train_dataset.map(
    tokenize,
    remove_columns=train_dataset.column_names,
)

val_dataset = val_dataset.map(
    tokenize,
    remove_columns=val_dataset.column_names,
)


# ============================================================
# DATA COLLATOR
# ============================================================

data_collator = DataCollatorForLanguageModeling(

    tokenizer=tokenizer,

    mlm=False,
)


# ============================================================
# TRAINING CONFIGURATION
# ============================================================

training_args = TrainingArguments(

    output_dir=OUTPUT_DIR,

    # We deliberately use a smaller learning rate
    # than the previous experiment.
    learning_rate=2e-5,

    # Two passes through the clean dataset.
    num_train_epochs=2,

    per_device_train_batch_size=2,

    per_device_eval_batch_size=2,

    weight_decay=0.01,

    logging_steps=10,

    eval_strategy="epoch",

    save_strategy="epoch",

    save_total_limit=1,

    report_to="none",

    fp16=False,

    dataloader_pin_memory=False,

    optim="adamw_torch",
)


# ============================================================
# TRAINER
# ============================================================

trainer = Trainer(

    model=model,

    args=training_args,

    train_dataset=train_dataset,

    eval_dataset=val_dataset,

    data_collator=data_collator,
)


# ============================================================
# TRAIN
# ============================================================

print("\n")
print("=" * 70)
print("STARTING CLEAN LoRA TRAINING")
print("=" * 70)

print()

trainer.train()


# ============================================================
# VALIDATION
# ============================================================

print("\n")
print("=" * 70)
print("FINAL VALIDATION")
print("=" * 70)

metrics = trainer.evaluate()

print(metrics)


# ============================================================
# SAVE LoRA ADAPTER
# ============================================================

print("\n")
print("Saving LoRA adapter...")

model.save_pretrained(
    OUTPUT_DIR
)

tokenizer.save_pretrained(
    OUTPUT_DIR
)


print("\n")
print("=" * 70)
print("TRAINING COMPLETE")
print("=" * 70)

print(f"\nLoRA adapter saved to:")
print(OUTPUT_DIR)