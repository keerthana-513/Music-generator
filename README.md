# CodeAlpha_MusicGeneration

Task 3 of the CodeAlpha Artificial Intelligence Internship.

An LSTM neural network that learns patterns from classical music (Bach chorales) and generates new music, saved as both a MIDI file and a playable WAV audio file.

## Features
- Dataset: the Bach chorales bundled with `music21` (no download needed), or your own `.mid` files in a `midi_songs/` folder
- Preprocessing with `music21`: every note or chord becomes a token (MIDI pitch numbers), then tokens become fixed-length sequences
- Model: Embedding -> 2-layer LSTM -> Linear layer (PyTorch) that predicts the next note or chord
- Training with Adam, gradient clipping and a validation split; the best model is saved
- Generation with temperature sampling from a random real seed passage
- Output as `.mid` and as `.wav` (built-in synthesizer, no extra software needed)

## Tech Stack
Python, PyTorch, music21, NumPy

## Project Structure
```
utils.py       data loading, tokenizing, MIDI and WAV writers
model.py       LSTM model
train.py       training script
generate.py    music generation script
requirements.txt
```

## Run Locally
```bash
git clone https://github.com/keerthana-513/CodeAlpha_MusicGeneration.git
cd CodeAlpha_MusicGeneration
pip install -r requirements.txt
python train.py --epochs 30
python generate.py --length 200 --temperature 1.0
```
Output files: `outputs/generated.mid` and `outputs/generated.wav`.

Options:
- `--midi-dir midi_songs` train on your own MIDI files (jazz, classical, etc.)
- `--temperature 0.8` safer and more repetitive, `1.2` more random
- `--length 400` longer piece

## How It Works
1. **Collect:** MIDI or MusicXML scores are loaded with music21.
2. **Preprocess:** scores are flattened into chords, and each note or chord is turned into a token. Tokens are mapped to integers.
3. **Sequences:** a sliding window of 32 tokens is used as input, and the next token is the target.
4. **Train:** the LSTM learns to predict the next token by minimizing cross-entropy loss.
5. **Generate:** starting from a real 32-token seed, the model repeatedly predicts the next token (sampled with temperature) and appends it.
6. **Convert:** the generated tokens are written to MIDI and rendered to WAV.

## Limitations and Ideas for Improvement
- Every generated step has the same length, so rhythm is simple. Adding note durations to the tokens would improve this.
- Training on a small dataset makes the model partly repeat patterns from the training music.
- Try a bigger dataset, more epochs, an attention/Transformer model, or a GAN.

## Author
<Your Name> - CodeAlpha AI Intern
