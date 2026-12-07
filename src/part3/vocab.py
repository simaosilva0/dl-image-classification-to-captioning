"""Q3.1: our tokenizer and word-level vocabulary, built from the training captions only.

    vocab = Vocabulary.from_captions(data["train"]["captions"], min_count=5)
    ids = vocab.encode("A dog on a bed.")    # ids of <bos> a dog on a bed . <eos>
    vocab.decode(ids)                        # ["a", "dog", "on", "a", "bed", "."]
    caption_loaders(data, vocab.encode, vocab.pad_id, batch_size=64)    # the skeleton's loaders
"""

import string
from collections import Counter

SPECIALS = ("<pad>", "<unk>", "<bos>", "<eos>")        # ids 0, 1, 2, 3


def tokenize(caption):
    """Lowercase, put a space around every punctuation character, split on whitespace:
    "A double-decker bus." -> ["a", "double", "-", "decker", "bus", "."]"""
    spaced = "".join(f" {c} " if c in string.punctuation else c for c in caption.lower())
    return spaced.split()


def word_counts(captions):
    """How many times each token appears in N lists of captions, e.g. data["train"]["captions"]."""
    return Counter(token for image_captions in captions for caption in image_captions
                   for token in tokenize(caption))


class Vocabulary:
    """The 4 special tokens, then the tokens seen at least `min_count` times in the training
    captions, most frequent first. Every other token becomes <unk>."""

    def __init__(self, words):
        self.tokens = list(SPECIALS) + list(words)                     # id -> token
        self.ids = {token: i for i, token in enumerate(self.tokens)}   # token -> id
        self.pad_id, self.unk_id, self.bos_id, self.eos_id = range(len(SPECIALS))

    @classmethod
    def from_captions(cls, captions, min_count):
        counts = word_counts(captions)
        frequent = [w for w, n in counts.items() if n >= min_count]
        return cls(sorted(frequent, key=lambda w: (-counts[w], w)))

    def __len__(self):
        return len(self.tokens)

    def encode(self, caption):
        """Caption string -> token ids, <bos> first and <eos> last (the `encode` that data.py asks for)."""
        return ([self.bos_id] + [self.ids.get(token, self.unk_id) for token in tokenize(caption)]
                + [self.eos_id])

    def decode(self, ids):
        """Token ids -> tokens, up to the first <eos> and without <bos> and <pad>, as the metrics
        expect. <unk> stays: it never matches a reference word."""
        tokens = []
        for i in ids:
            if i == self.eos_id:
                break
            if i not in (self.bos_id, self.pad_id):
                tokens.append(self.tokens[i])
        return tokens
