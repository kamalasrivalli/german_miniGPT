from fastapi import FastAPI
from pydantic import BaseModel

from lora_generate import (
    generate,
    lora_model,
)

from guardrails import (
    check_input,
    check_output,
)


# ============================================================
# API
# ============================================================

app = FastAPI(
    title="German Tutor API",
    description="Qwen + LoRA German language tutor",
    version="1.0",
)


# ============================================================
# Request format
# ============================================================

class Question(BaseModel):
    question: str


# ============================================================
# Health check
# ============================================================

@app.get("/")
def health_check():

    return {
        "status": "ok",
        "model": "Qwen2.5-0.5B-Instruct + LoRA",
        "service": "German Tutor",
    }


# ============================================================
# Generate answer
# ============================================================

@app.post("/generate")
def generate_answer(request: Question):

    question = request.question

    # --------------------------------------------------------
    # INPUT GUARDRAIL
    # --------------------------------------------------------

    allowed, message = check_input(question)

    if not allowed:

        return {
            "allowed": False,
            "answer": message,
        }


    # --------------------------------------------------------
    # LoRA MODEL
    # --------------------------------------------------------

    answer = generate(
        lora_model,
        question,
    )


    # --------------------------------------------------------
    # OUTPUT GUARDRAIL
    # --------------------------------------------------------

    if not check_output(answer):

        return {
            "allowed": False,
            "answer": "Output rejected by guardrail.",
        }


    # --------------------------------------------------------
    # RESPONSE
    # --------------------------------------------------------

    return {
        "allowed": True,
        "answer": answer,
    }