# Q3.1: our tokenizer and word-level vocabulary, built from the training captions only.
#     vocab = Vocabulary.from_captions(data["train"]["captions"], min_count=5)
#     vocab.encode("A dog on a bed.")  gives the ids of  <bos> a dog on a bed . <eos>

import string
from collections import Counter

# the special tokens, with ids 0, 1, 2, 3
SPECIALS = ("<pad>", "<unk>", "<bos>", "<eos>")


# Lowercase a caption, put spaces around punctuation and split it: "A bus." -> ["a", "bus", "."]
def tokenize(caption):
    spaced = ""
    for char in caption.lower():
        if char in string.punctuation:
            spaced += " " + char + " "
        else:
            spaced += char
    return spaced.split()


# How many times each token appears in a list with the captions of every image.
def word_counts(captions):
    counts = Counter()
    for image_captions in captions:
        for caption in image_captions:
            for token in tokenize(caption):
                counts[token] += 1
    return counts


# The 4 special tokens, then the frequent training tokens (most frequent first). Others are <unk>.
class Vocabulary:

    # Build the vocabulary from a list of words (without the special tokens).
    def __init__(self, words):
        # id -> token
        self.tokens = list(SPECIALS) + list(words)
        # token -> id
        self.ids = {}
        for i in range(len(self.tokens)):
            self.ids[self.tokens[i]] = i

        self.pad_id = 0
        self.unk_id = 1
        self.bos_id = 2
        self.eos_id = 3

    # The vocabulary of the tokens seen at least min_count times in the captions.
    @classmethod
    def from_captions(cls, captions, min_count):
        counts = word_counts(captions)
        frequent = []
        for word in counts:
            if counts[word] >= min_count:
                frequent.append(word)

        # most frequent first; words with the same count stay in alphabetical order (sort is stable)
        frequent.sort()
        frequent.sort(key=counts.get, reverse=True)
        return cls(frequent)

    # Number of tokens, special ones included.
    def __len__(self):
        return len(self.tokens)

    # Caption string -> token ids, with <bos> first and <eos> last.
    def encode(self, caption):
        ids = [self.bos_id]
        for token in tokenize(caption):
            if token in self.ids:
                ids.append(self.ids[token])
            else:
                ids.append(self.unk_id)
        ids.append(self.eos_id)
        return ids

    # Token ids -> tokens, up to the first <eos> and without <bos> and <pad> (<unk> stays).
    def decode(self, ids):
        tokens = []
        for i in ids:
            if i == self.eos_id:
                break
            if i != self.bos_id and i != self.pad_id:
                tokens.append(self.tokens[i])
        return tokens
