from datasets import load_dataset

dataset = load_dataset(
    "HuggingFaceFW/fineweb-2",
    name="deu_Latn",
    split="train",
    streaming=True,
)

max_chars = 10_000_000
total = 0

with open("german_corpus.txt", "w", encoding="utf-8") as f:

    for example in dataset:
        text = example["text"].strip()

        if not text:
            continue

        remaining = max_chars - total
        text = text[:remaining]

        f.write(text)
        f.write("\n")

        total += len(text)

        if total >= max_chars:
            break

print(f"Saved {total:,} characters.")