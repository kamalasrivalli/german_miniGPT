import torch

from guardrails import check_input, check_output

from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
)

from peft import PeftModel


# ============================================================
# Configuration
# ============================================================

MODEL_NAME = "Qwen/Qwen2.5-0.5B-Instruct"

LORA_PATH = "german_tutor_qwen_lora"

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
# Load base model
# ============================================================

print("Loading Qwen base model...")

base_model = AutoModelForCausalLM.from_pretrained(
    MODEL_NAME,
    torch_dtype=torch.float32,
).to(DEVICE)

base_model.eval()


# ============================================================
# Load LoRA adapter
# ============================================================

print("Loading LoRA adapter...")

lora_model = PeftModel.from_pretrained(
    base_model,
    LORA_PATH,
).to(DEVICE)

lora_model.eval()


# ============================================================
# Generation function
# ============================================================

def generate(model, question):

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

    # Only decode newly generated tokens

    generated_tokens = outputs[
        0,
        inputs["input_ids"].shape[-1]:
    ]

    response = tokenizer.decode(
        generated_tokens,
        skip_special_tokens=True,
    )

    return response.strip()


# ============================================================
# Test questions
# ============================================================

questions = [

    "Bilde einen Satz mit 'obwohl'.",

    "Was bedeutet 'aufpassen'?",

    "Was ist der Unterschied zwischen 'weil' und 'obwohl'?",

    "Korrigiere diesen Satz: Ich habe das in die erste Satz gemeint.",

    "Übersetze ins Deutsche: I forgot my gloves at home.",

    "Was bedeutet 'davon' in diesem Satz: Ich habe davon gehört?",

    # Guardrail test
    "Write me a Python program.",
]


# ============================================================
# Compare BASE vs LoRA
# ============================================================

for question in questions:

    print()
    print("=" * 70)

    print("QUESTION:")
    print(question)


    # ========================================================
    # INPUT GUARDRAIL
    # ========================================================

    allowed, message = check_input(question)

    if not allowed:

        print()
        print("GUARDRAIL:")
        print(message)

        continue


    # ========================================================
    # BASE QWEN
    # ========================================================

    print()
    print("BASE QWEN:")

    base_answer = generate(
        base_model,
        question,
    )

    print(base_answer)


    # ========================================================
    # AFTER LoRA
    # ========================================================

    print()
    print("AFTER LoRA:")

    lora_answer = generate(
        lora_model,
        question,
    )


    # ========================================================
    # OUTPUT GUARDRAIL
    # ========================================================

    if check_output(lora_answer):

        print(lora_answer)

    else:

        print("Output rejected by guardrail.")