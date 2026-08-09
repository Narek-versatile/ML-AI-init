"""
this file is used to read input.txt and convert it into a tensor of integers 
which can be used for training a model 
"""

import torch
from helpers.coders import CharTokenizer


def load_data(path = "data/input.txt", split_ratio=0.9):
    """
        Split the data into train and validation sets based on the split_ratio.
        Return train_data and val_data.
    """
    text = open(path, "r", encoding="utf-8", newline="").read()

    tok = CharTokenizer(text)
    data = torch.tensor(tok.encode(text), dtype=torch.long)
    split_index = int(len(data) * split_ratio)


    train_data = data[:split_index]
    val_data = data[split_index:]
    assert len(train_data) + len(val_data) == len(data), "train_data and val_data do not sum up to data length"
    
    return train_data, val_data, tok


def get_batch(data: torch.Tensor, block_size: int, batch_size: int):
    """
        Generate a batch of data for training.
        Each batch consists of `batch_size` sequences of length `block_size`.
        The target is the next character for each character in the input sequence.
    """

    # Generate random starting positions
    start_indices = torch.randint(0, len(data) - block_size, (batch_size,))
    x = torch.stack([data[i:i + block_size] for i in start_indices])
    y = torch.stack([data[i + 1:i + block_size + 1] for i in start_indices])

    return x, y



if __name__ == "__main__":

    train_data, val_data, tok = load_data("data/input.txt", split_ratio=0.9)

    batch_size = 4
    block_size = 8

    x, y = get_batch(train_data, block_size, batch_size)
    print(f"x.shape: {x.shape}, y.shape: {y.shape}")

    for b in range(batch_size):
        for t in range(block_size):
            print(f"{x[b, :t+1].tolist()} → {y[b, t]}")
    # the cycle above is to show the input and target pairs for each batch and time step

    assert torch.Size([batch_size, block_size]) == x.shape, "x shape is not correct"
    assert torch.Size([batch_size, block_size]) == y.shape, "y shape is not correct"



