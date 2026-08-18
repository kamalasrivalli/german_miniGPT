# German Tutor LLM

A fine-tuned German language tutor built with Qwen2.5-0.5B-Instruct and LoRA, with evaluation, guardrails, FastAPI serving, Docker containerization, and Kubernetes deployment.

## Project Overview

This project fine-tunes a small instruction-tuned language model to act as a German language tutor.

The system can handle German vocabulary, grammar explanations, sentence correction, and translation tasks.

## Architecture

```text
User Question
      |
      v
Input Guardrail
      |
      v
Qwen2.5-0.5B-Instruct
      +
LoRA Adapter
      |
      v
Output Guardrail
      |
      v
FastAPI
      |
      v
Docker
      |
      v
Kubernetes

Fine-Tuning
Base Model

Qwen/Qwen2.5-0.5B-Instruct

Method

LoRA (Low-Rank Adaptation)

The model was fine-tuned using approximately 1,500 German tutoring examples.

The LoRA configuration targets the attention projection layers:

q_proj
k_proj
v_proj
o_proj

Training used a train/validation split with held-out examples for evaluation.

Evaluation

The fine-tuned model was evaluated against the original base model on held-out examples.

Metric	Base Qwen	LoRA Qwen
Validation Loss	3.8559	0.8393
Perplexity	47.27	2.31

Validation loss improvement:

78.23%

This indicates that the LoRA adapter learned the distribution of the German tutoring dataset.

Guardrails

The inference pipeline includes:

Input validation
Output validation
Rejection of inappropriate requests

This helps constrain the model to its intended German tutoring use case.

API

The model is served through FastAPI.

Health Check

GET /

Generate Answer

POST /generate

Example request:

{
  "question": "Was bedeutet dabei?"
}

Example response:

{
  "allowed": true,
  "answer": "Dabei kann sich auf eine Handlung oder Tätigkeit beziehen..."
}

Docker

The FastAPI application is packaged as a Docker image.

docker build -t german-tutor .

Run locally:

docker run -p 8000:8000 german-tutor

Kubernetes

The Dockerized application is deployed to a local Kubernetes cluster using Docker Desktop Kubernetes.

Kubernetes manages the application as a Deployment and exposes it through a Service.

kubectl apply -f k8s-deployment.yaml

Check the deployment:

kubectl get pods
kubectl get services

Technologies

Python
PyTorch
Hugging Face Transformers
Qwen2.5
PEFT / LoRA
FastAPI
Pydantic
Docker
Kubernetes

Project Structure

german_miniGPT/
│
├── data/
│
├── src/
│   ├── lora_finetune.py
│   ├── lora_generate.py
│   ├── app.py
│   └── guardrails.py
│
├── german_tutor_qwen_lora_FINAL/
│
├── Dockerfile
├── requirements.txt
├── .dockerignore
├── k8s-deployment.yaml
├── README.md
└── .gitignore

Key Learning Outcomes

1. Parameter-efficient fine-tuning with LoRA
2. Dataset preparation and held-out evaluation
3. Model comparison using validation loss and perplexity
4. Building inference guardrails
5. Serving a fine-tuned LLM through FastAPI
6. Containerizing an ML inference service with Docker
7. Deploying the service using Kubernetes