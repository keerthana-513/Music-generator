"""Generate new music.   python generate.py --length 200 --temperature 1.0"""
import argparse
import random

import torch

from model import MusicLSTM
from utils import SEQ_LEN, tokens_to_midi, tokens_to_wav

p = argparse.ArgumentParser()
p.add_argument("--length", type=int, default=200, help="number of notes/chords to generate")
p.add_argument("--temperature", type=float, default=1.0, help="lower = safer, higher = more random")
p.add_argument("--out", default="outputs/generated")
args = p.parse_args()

ckpt = torch.load("outputs/model.pt", map_location="cpu")
vocab, tokens = ckpt["vocab"], ckpt["tokens"]
t2i = {t: i for i, t in enumerate(vocab)}

model = MusicLSTM(len(vocab))
model.load_state_dict(ckpt["state"])
model.eval()

# Start from a random real passage, then let the model continue it.
start = random.randint(0, len(tokens) - SEQ_LEN - 1)
seq = [t2i[t] for t in tokens[start:start + SEQ_LEN]]
generated = []
with torch.no_grad():
    for _ in range(args.length):
        logits = model(torch.tensor([seq[-SEQ_LEN:]]))[0] / max(args.temperature, 1e-3)
        nxt = torch.multinomial(torch.softmax(logits, dim=-1), 1).item()
        seq.append(nxt)
        generated.append(vocab[nxt])

tokens_to_midi(generated, args.out + ".mid")
tokens_to_wav(generated, args.out + ".wav")
print(f"Saved {args.out}.mid and {args.out}.wav")
