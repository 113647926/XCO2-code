import torch
from torch import nn


class TemporalAttention(nn.Module):
    def __init__(self, input_size: int, attention_size: int):
        super().__init__()
        self.projection = nn.Linear(input_size, attention_size)
        self.score = nn.Linear(attention_size, 1, bias=False)

    def forward(self, sequence):
        scores = self.score(torch.tanh(self.projection(sequence)))
        weights = scores.softmax(dim=1)
        return (weights * sequence).sum(dim=1)
