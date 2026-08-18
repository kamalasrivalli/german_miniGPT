FROM python:3.11-slim

WORKDIR /app

COPY requirements.txt .

RUN pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu torch==2.8.0

RUN pip install --no-cache-dir -r requirements.txt

COPY src/ ./src/
COPY german_tutor_qwen_lora_FINAL/ ./german_tutor_qwen_lora_FINAL/

WORKDIR /app/src

EXPOSE 8000

CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]