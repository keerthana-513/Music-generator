"""Train the LSTM on note sequences.   python train.py --epochs 40"""
import argparse
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset, random_split

from model import MusicLSTM
from utils import SEQ_LEN, build_vocab, load_tokens, make_sequences

p = argparse.ArgumentParser()
p.add_argument("--midi-dir", default="midi_songs", help="folder with your own .mid files (optional)")
p.add_argument("--max-files", type=int, default=371)
p.add_argument("--epochs", type=int, default=30)
p.add_argument("--batch", type=int, default=128)
p.add_argument("--lr", type=float, default=1e-3)
args = p.parse_args()

device = "cuda" if torch.cuda.is_available() else "cpu"
tokens = load_tokens(args.midi_dir, args.max_files)
vocab, t2i = build_vocab(tokens)
ids = [t2i[t] for t in tokens]
print(f"{len(tokens)} tokens, vocabulary size {len(vocab)}, device {device}")

X, y = make_sequences(ids)
ds = TensorDataset(torch.from_numpy(X), torch.from_numpy(y))
n_val = max(1, int(0.1 * len(ds)))
train_ds, val_ds = random_split(ds, [len(ds) - n_val, n_val], generator=torch.Generator().manual_seed(0))
train_dl = DataLoader(train_ds, batch_size=args.batch, shuffle=True)
val_dl = DataLoader(val_ds, batch_size=args.batch)

model = MusicLSTM(len(vocab)).to(device)
opt = torch.optim.Adam(model.parameters(), lr=args.lr)
loss_fn = nn.CrossEntropyLoss()
best = float("inf")
Path("outputs").mkdir(exist_ok=True)

for epoch in range(1, args.epochs + 1):
    model.train()
    total = 0.0
    for xb, yb in train_dl:
        xb, yb = xb.to(device), yb.to(device)
        opt.zero_grad()
        loss = loss_fn(model(xb), yb)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        opt.step()
        total += loss.item() * len(xb)
    model.eval()
    with torch.no_grad():
        val = sum(loss_fn(model(xb.to(device)), yb.to(device)).item() * len(xb) for xb, yb in val_dl) / len(val_ds)
    print(f"epoch {epoch:3d}/{args.epochs}  train loss {total / len(train_ds):.3f}  val loss {val:.3f}")
    if val < best:
        best = val
        torch.save({"state": model.state_dict(), "vocab": vocab, "tokens": tokens}, "outputs/model.pt")

print(f"Done. Best validation loss {best:.3f}. Model saved to outputs/model.pt")
