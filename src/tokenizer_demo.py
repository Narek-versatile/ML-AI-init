import os

from helpers.coders import CharTokenizer

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
INPUT_PATH = os.path.join(ROOT, "data", "input.txt")
VOCAB_PATH = os.path.join(ROOT, "data", "vocab.json")

with open(INPUT_PATH, "r", newline="", encoding="utf-8") as file:
    print("Loading input data...")
    data = file.read()
    print("Input data:", data[:100], "...")  # Print only the first 100 characters for brevity
    tok = CharTokenizer(data)

    print("Encoding text...")
    encoded = tok.encode(data)
    print("Encoded text:", encoded[:100], "...")  # Print only the first 100 encoded values for brevity
    print("Decoding text...")
    decoded = tok.decode(encoded)
    print("Decoded text:", decoded[:50], "...")  # Print only the first 50 decoded values for brevity

    assert data == decoded, "Decoded text does not match original text!"

    tok.save(VOCAB_PATH)
    loaded_tok = CharTokenizer.load(VOCAB_PATH)
    print("Loaded tokenizer character set:", loaded_tok.itos)
    assert tok.encode(data) == loaded_tok.encode(data), "Loaded tokenizer encoding does not match original tokenizer encoding!"
    assert tok.itos == loaded_tok.itos, "Loaded tokenizer character set does not match original tokenizer character set!"
    print(type(loaded_tok.itos), "<-- Loaded tokenizer itos type vs original tokenizer itos type -->", type(tok.itos))
