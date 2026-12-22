#!/usr/bin/env python3
"""Builds wordspace/config/words.bin: the vocabulary, its embeddings and the 3D layout.

Only needed to change the vocabulary or the layout; the result is committed.

  pip install numpy==2.5.3 msgpack umap-learn==0.6.1 wordfreq better-profanity
  # the model: conda-forge's spacy-model-en_core_web_lg 3.8.0, or `spacy download en_core_web_lg`
  python build_words.py <en_core_web_lg>/vocab ../config/words.bin

The embeddings are the vectors of spaCy's en_core_web_lg 3.8.0 (MIT; the vectors themselves are
Explosion's, trained on OSCAR, Wikipedia, OpenSubtitles and news, CC0). The order of the words comes
from wordfreq (data: CC BY-SA 4.0). Vulgar words are left out with better-profanity's list.

Steps: take the most frequent words that have an embedding; subtract the mean vector, which all words
share and which hides differences; lay them out in 3D with UMAP on cosine distance; keep the
directions with the most variance (PCA), as signed bytes.

words.bin, little endian:
  char[4] "PLRW", uint32 version = 1, uint32 words, uint32 dimensions
  float32 position[words][3]         UMAP layout, centred, most words within a radius of 10
  float32 frequency[words]           Zipf scale: log10 of the uses per billion words
  int8    vector[words][dimensions]  PCA order, the largest component of all is 127
  char    text[]                     the words, each followed by a newline, most frequent first
"""
import re
import struct
import sys
from importlib import resources

import msgpack
import numpy as np
import umap
from wordfreq import top_n_list, zipf_frequency

WORDS = 20000
DIMENSIONS = 192
RADIUS = 10.0
ALSO_VULGAR = {"dicks", "rapes", "scumbag"}  # missing in better-profanity's list


def spacy_hash(text, seed=1):
    """MurmurHash64A, spaCy's key for a string."""
    mask, m, data = 0xFFFFFFFFFFFFFFFF, 0xC6A4A7935BD1E995, text.encode()
    h = seed ^ (len(data) * m & mask)
    whole = len(data) // 8 * 8
    for i in range(0, whole, 8):
        k = int.from_bytes(data[i : i + 8], "little") * m & mask
        k = (k ^ (k >> 47)) * m & mask
        h = (h ^ k) * m & mask
    if data[whole:]:
        h = (h ^ int.from_bytes(data[whole:], "little")) * m & mask
    h = (h ^ (h >> 47)) * m & mask
    return h ^ (h >> 47)


def normalized(x):
    return x / np.linalg.norm(x, axis=1, keepdims=True)


def main(vocab, out):
    vectors = np.load(f"{vocab}/vectors", mmap_mode="r")
    with open(f"{vocab}/key2row", "rb") as f:
        rows = msgpack.unpackb(f.read(), strict_map_key=False)
    vulgar = set((resources.files("better_profanity") / "profanity_wordlist.txt").read_text().split("\n")) | ALSO_VULGAR

    words, picked, seen = [], [], set()
    for word in top_n_list("en", 4 * WORDS):
        row = rows.get(spacy_hash(word), -1)
        # The same row for two words means that one of them has no vector of its own.
        if not re.fullmatch("[a-z]{2,}|a|i", word) or word in vulgar or row < 0 or row in seen:
            continue
        seen.add(row)
        words.append(word)
        picked.append(row)
        if len(words) == WORDS:
            break
    x = normalized(np.array(vectors[picked], dtype=np.float32))
    x = normalized(x - x.mean(axis=0))

    layout = umap.UMAP(n_components=3, metric="cosine", n_neighbors=20, min_dist=0.35, spread=1.5,
                       random_state=1).fit_transform(x)
    layout = layout - np.median(layout, axis=0)
    r = np.linalg.norm(layout, axis=1, keepdims=True)
    layout *= RADIUS / np.percentile(r, 95)
    # Pull far islands in, so that they do not make the cloud look small.
    r = np.linalg.norm(layout, axis=1, keepdims=True)
    far = np.maximum(r / RADIUS, 1.0)
    layout *= (1.0 + np.log(far)) / far

    _, directions = np.linalg.eigh(x.T @ x)
    reduced = normalized(x @ directions[:, ::-1][:, :DIMENSIONS])
    quantized = np.round(reduced / np.abs(reduced).max() * 127).astype(np.int8)

    frequency = np.array([zipf_frequency(w, "en") for w in words], dtype="<f4")
    with open(out, "wb") as f:
        f.write(struct.pack("<4sIII", b"PLRW", 1, len(words), DIMENSIONS))
        f.write(layout.astype("<f4").tobytes())
        f.write(frequency.tobytes())
        f.write(quantized.tobytes())
        f.write("".join(w + "\n" for w in words).encode())


if __name__ == "__main__":
    main(*sys.argv[1:])
