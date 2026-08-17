import torch

from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
)


# ============================================================
# Configuration
# ============================================================

MODEL_NAME = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"

DEVICE = (
    "mps"
    if torch.backends.mps.is_available()
    else "cpu"
)


# ============================================================
# Load tokenizer
# ============================================================

print("Loading tokenizer...")

tokenizer = AutoTokenizer.from_pretrained(
    MODEL_NAME
)


# ============================================================
# Load LLaMA
# ============================================================

print("Loading LLaMA...")

model = AutoModelForCausalLM.from_pretrained(
    MODEL_NAME,
    torch_dtype=torch.float32,
).to(DEVICE)

model.eval()


# ============================================================
# Test generation
# ============================================================

question = "Erkläre mir auf Deutsch, was 'obwohl' bedeutet."

messages = [
    {
        "role": "user",
        "content": question,
    }
]


inputs = tokenizer.apply_chat_template(
    messages,
    add_generation_prompt=True,
    return_tensors="pt",
    return_dict=True,
).to(DEVICE)


with torch.no_grad():

    outputs = model.generate(
        **inputs,
        max_new_tokens=100,
        do_sample=False,
        pad_token_id=tokenizer.eos_token_id,
    )


# ============================================================
# Decode only the new answer
# ============================================================

generated_tokens = outputs[
    0,
    inputs["input_ids"].shape[-1]:
]

answer = tokenizer.decode(
    generated_tokens,
    skip_special_tokens=True,
)


print()
print("=" * 70)
print("QUESTION:")
print(question)

print()
print("LLAMA:")
print(answer.strip())