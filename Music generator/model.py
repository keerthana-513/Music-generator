import torch
import torch.nn as nn


class MusicLSTM(nn.Module):
    """Embedding -> 2-layer LSTM -> linear layer that predicts the next token."""

    def __init__(self, vocab_size, emb=128, hidden=256, layers=2, dropout=0.3):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, emb)
        self.lstm = nn.LSTM(emb, hidden, layers, batch_first=True, dropout=dropout)
        self.drop = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden, vocab_size)

    def forward(self, x):
        out, _ = self.lstm(self.embed(x))
        return self.fc(self.drop(out[:, -1, :]))
