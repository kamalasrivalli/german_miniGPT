from tokenizers import Tokenizer
from tokenizers.models import BPE
from tokenizers.trainers import BpeTrainer
from tokenizers.pre_tokenizers import ByteLevel
from tokenizers.decoders import ByteLevel as ByteLevelDecoder


CORPUS = "german_corpus.txt"
TOKENIZER_PATH = "tokenizer.json"

VOCAB_SIZE = 16000


def train_tokenizer():
    tokenizer = Tokenizer(
        BPE(unk_token="[UNK]")
    )

    tokenizer.pre_tokenizer = ByteLevel()
    tokenizer.decoder = ByteLevelDecoder()

    trainer = BpeTrainer(
        vocab_size=VOCAB_SIZE,
        min_frequency=2,
        special_tokens=[
            "[PAD]",
            "[UNK]",
            "[BOS]",
            "[EOS]",
        ],
    )

    tokenizer.train(
        [CORPUS],
        trainer
    )

    tokenizer.save(TOKENIZER_PATH)

    print(f"Tokenizer saved to {TOKENIZER_PATH}")
    print(f"Vocabulary size: {tokenizer.get_vocab_size()}")


def test_tokenizer():

    tokenizer = Tokenizer.from_file(
        TOKENIZER_PATH
    )

    text = (
        "Berlin ist die Hauptstadt "
        "von Deutschland."
    )

    encoded = tokenizer.encode(text)

    print("\nOriginal:")
    print(text)

    print("\nToken IDs:")
    print(encoded.ids)

    print("\nTokens:")
    print(encoded.tokens)

    print("\nDecoded:")
    print(tokenizer.decode(encoded.ids))


if __name__ == "__main__":

    train_tokenizer()
    test_tokenizer()