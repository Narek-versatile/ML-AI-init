#TODO polish later... maybe

import torch
import torch.nn as nn
from torch.nn import functional as F

from helpers.coders import CharTokenizer
from data import load_data, get_batch

class BigramLanguageModel(nn.Module):
    def __init__(self, vocab_size):
        super().__init__()
        self.token_embedding_table = nn.Embedding(vocab_size, vocab_size)


    def forward(self, idx):
        logits = self.token_embedding_table(idx) # (B, T) -> (B, T, C) where B is batch size, T is sequence length, C is vocab size
        #but we need to calculate cross entropy loss, so we need to reshape the logits to (B*T, C) and targets to (B*T)
        #calculated outside for reusability, but we can also do it here if needed
        # aslo need to match batch size of targets, so we need to reshape the targets to (B*T)
        return logits

if __name__ == "__main__":
    train_data, val_data, tok = load_data("data/input.txt", split_ratio=0.9)
    vocab_size = len(tok.itos)

    x, y = get_batch(train_data, block_size=8, batch_size=4)

    model = BigramLanguageModel(vocab_size)
    logits = model(x)
    logits = logits.view(-1, logits.size(-1)) # (B*T, C)

    targets = y.view(-1)  # Reshape targets to (B*T)

    loss = F.cross_entropy(logits, targets)

    print(f"Logits shape: {logits.shape}, Targets shape: {targets.shape}, Loss: {loss.item()}")