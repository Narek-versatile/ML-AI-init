import json

class CharTokenizer:
    def __init__(self, text = "", itos=None):
        if itos is None:
            srted = sorted(set(text))
            self.stoi = {char: i for i, char in enumerate(srted)}
            self.itos = srted

        else:
            self.itos = itos
            self.stoi = {char: i for i, char in enumerate(itos)}

    def encode(self, text):
        return [self.stoi[char] for char in text]

    def decode(self, code):
        return "".join([self.itos[i] for i in code])

    def __len__(self):
        return len(self.stoi)

    def save(self, path):
        # using json to save the character set to a file
        with open(path, "w", newline="", encoding="utf-8") as f:
            json.dump(self.itos, f)
        

    @classmethod
    def load(cls, path):
        with open(path, "r", newline="", encoding="utf-8") as f:
            chars = json.load(f)
        return cls(itos = list(chars))

