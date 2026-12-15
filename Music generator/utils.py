"""Data loading and MIDI/WAV helpers (no deep-learning imports here)."""
import json
import wave
from pathlib import Path

import numpy as np
from music21 import chord, converter, corpus, note, stream, tempo
from music21.corpus import chorales

SEQ_LEN = 32      # how many previous steps the model sees
STEP = 0.5        # length of every generated step, in quarter notes
SECONDS_PER_STEP = 0.4
SAMPLE_RATE = 22050


def extract_tokens(score):
    """Turn a score into a list of tokens. A token is a note or chord,
    written as MIDI pitch numbers joined by dots (e.g. '60' or '60.64.67')."""
    tokens = []
    for el in score.chordify().recurse().notes:
        if isinstance(el, note.Note):
            tokens.append(str(el.pitch.midi))
        elif isinstance(el, chord.Chord):
            tokens.append(".".join(str(p.midi) for p in sorted(el.pitches)))
    return tokens


def load_tokens(midi_dir=None, max_files=371, cache="data/tokens.json"):
    """Use your own MIDI files from `midi_dir`, or the Bach chorales that ship
    with music21 if no folder is given."""
    cache = Path(cache)
    if cache.exists():
        print(f"Loading cached tokens from {cache}")
        return json.loads(cache.read_text())

    if midi_dir and Path(midi_dir).exists():
        files = [str(p) for p in Path(midi_dir).rglob("*") if p.suffix.lower() in (".mid", ".midi")]
        print(f"Found {len(files)} MIDI files in {midi_dir}")
    else:
        midi_dir = None
        files = list(chorales.Iterator(1, min(max_files, 371), returnType="filename"))
        print(f"Using {len(files)} Bach chorales from the music21 corpus")
    files = files[:max_files]

    tokens = []
    for i, f in enumerate(files, 1):
        try:
            score = converter.parse(f) if midi_dir else corpus.parse(f)
            tokens.extend(extract_tokens(score))
        except Exception as e:
            print(f"  skipped {f}: {e}")
        if i % 25 == 0:
            print(f"  parsed {i}/{len(files)} files, {len(tokens)} tokens so far")

    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps(tokens))
    return tokens


def build_vocab(tokens):
    vocab = sorted(set(tokens))
    return vocab, {t: i for i, t in enumerate(vocab)}


def make_sequences(ids, seq_len=SEQ_LEN):
    X = np.array([ids[i:i + seq_len] for i in range(len(ids) - seq_len)], dtype=np.int64)
    y = np.array([ids[i + seq_len] for i in range(len(ids) - seq_len)], dtype=np.int64)
    return X, y


def _pitches(token):
    return [int(p) for p in token.split(".")]


def tokens_to_midi(tokens, path, bpm=100):
    s = stream.Stream()
    s.append(tempo.MetronomeMark(number=bpm))
    for i, tok in enumerate(tokens):
        el = chord.Chord(_pitches(tok))
        el.quarterLength = STEP
        s.insert(i * STEP + 0.0, el)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    s.write("midi", fp=str(path))


def tokens_to_wav(tokens, path):
    """Simple built-in synthesizer so you get playable audio without extra software."""
    n = int(SECONDS_PER_STEP * SAMPLE_RATE)
    t = np.arange(n) / SAMPLE_RATE
    envelope = np.minimum(1, t / 0.01) * np.exp(-3 * t)   # quick attack, gentle decay
    audio = []
    for tok in tokens:
        wave_ = np.zeros(n)
        for m in _pitches(tok):
            f = 440.0 * 2 ** ((m - 69) / 12)
            wave_ += np.sin(2 * np.pi * f * t) + 0.4 * np.sin(4 * np.pi * f * t)
        audio.append(wave_ * envelope / max(1, len(_pitches(tok))))
    audio = np.concatenate(audio)
    audio = audio / (np.abs(audio).max() + 1e-9) * 0.8
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SAMPLE_RATE)
        w.writeframes((audio * 32767).astype(np.int16).tobytes())
