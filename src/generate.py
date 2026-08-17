import torch
from tokenizers import Tokenizer


from gpt import GPT


TOKENIZER_PATH = "tokenizer.json"
MODEL_PATH = "german_gpt.pt"

DEVICE = (
    "mps"
    if torch.backends.mps.is_available()
    else "cpu"
)

MAX_NEW_TOKENS = 150
TEMPERATURE = 0.8
TOP_K = 40


# ------------------------------------------------------------
# Load
# ------------------------------------------------------------

tokenizer = Tokenizer.from_file(
    TOKENIZER_PATH
)

model = GPT().to(DEVICE)

model.load_state_dict(
    torch.load(
        MODEL_PATH,
        map_location=DEVICE
    )
)

model.eval()


# ------------------------------------------------------------
# Generation with KV cache
# ------------------------------------------------------------

def generate(prompt):

    token_ids = tokenizer.encode(
        prompt
    ).ids

    input_ids = torch.tensor(
        [token_ids],
        dtype=torch.long,
        device=DEVICE
    )

    past_kvs = None

    generated = input_ids

    with torch.no_grad():

        # ----------------------------------------------------
        # Process the prompt once
        # ----------------------------------------------------

        logits, past_kvs = model(
            input_ids,
            use_cache=True
        )

        # ----------------------------------------------------
        # Generate new tokens
        # ----------------------------------------------------

        for _ in range(MAX_NEW_TOKENS):

            next_logits = logits[:, -1, :]

            next_logits = (
                next_logits / TEMPERATURE
            )

            values, indices = torch.topk(
                next_logits,
                TOP_K
            )

            probabilities = torch.softmax(
                values,
                dim=-1
            )

            sampled = torch.multinomial(
                probabilities,
                num_samples=1
            )

            next_token = indices.gather(
                -1,
                sampled
            )

            generated = torch.cat(
                [
                    generated,
                    next_token
                ],
                dim=1
            )

            # ------------------------------------------------
            # IMPORTANT:
            # Only send the NEW token.
            # The previous K/V are already cached.
            # ------------------------------------------------

            logits, past_kvs = model(
                next_token,
                past_kvs=past_kvs,
                use_cache=True
            )

    return tokenizer.decode(
        generated[0].tolist()
    )


# ------------------------------------------------------------
# Test
# ------------------------------------------------------------

prompt = "Heute ist das Wetter"

text = generate(prompt)

print()
print("=" * 60)
print("PROMPT:")
print(prompt)

print()
print("GENERATED:")
print(text)

print("=" * 60)