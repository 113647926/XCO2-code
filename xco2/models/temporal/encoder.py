import torch
from torch import nn

from xco2.models.temporal.attention import TemporalAttention


class TemporalEncoder(nn.Module):
    def __init__(self, input_size, hidden_size=64, layers=1, attention_size=64, chunk_size=4096):
        super().__init__()
        self.chunk_size = chunk_size
        self.lstm = nn.LSTM(input_size, hidden_size, layers, batch_first=True, bidirectional=True)
        self.attention = TemporalAttention(2 * hidden_size, attention_size)

    def forward(self, dynamic):
        batch, steps, channels, height, width = dynamic.shape
        sequence = dynamic.permute(0, 3, 4, 1, 2).reshape(-1, steps, channels)
        contexts = []
        for chunk in sequence.split(self.chunk_size):
            hidden, _ = self.lstm(chunk)
            contexts.append(self.attention(hidden))
        contexts = torch.cat(contexts)
        return contexts.reshape(batch, height, width, -1).permute(0, 3, 1, 2).contiguous()
