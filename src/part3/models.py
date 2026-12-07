"""Q3.2: the captioner, in the style of Show and Tell (Vinyals et al., 2015).

An image encoder (a Part 2 classifier without its output layer) turns the image into a feature
vector f. A GRU decoder starts from h_0 = tanh(W_f LayerNorm(f) + b_f) and writes the caption one
token at a time:

    x_t = embedding of the previous token,   h_t = GRU(x_t, h_{t-1}),   p(next token) = softmax(W h_t + b)
"""

import torch
from torch import nn


class Captioner(nn.Module):
    """Image encoder + GRU decoder.

    Args:
        encoder: a Part 2 model (e.g. the CNN of Q2.5, maybe with its trained weights). Its output
            layer (features -> 10 class scores) is replaced by the identity, so it returns the
            features: 256 numbers for the CNN 32-64-128-256 (its global average pooling)
        vocab_size: number of tokens, special ones included (the size of the softmax)
        embed_dim: size of the word embeddings x_t
        hidden_dim: size of the GRU state h_t
        dropout: on the embeddings and on the GRU outputs, not on the recurrent connection
        freeze_encoder: if True, the encoder is not trained and always runs in eval mode (Q3.3)
    """

    def __init__(self, encoder, vocab_size, embed_dim=256, hidden_dim=512, dropout=0.3,
                 freeze_encoder=False):
        super().__init__()
        feature_dim = encoder.layers[-1].in_features
        encoder.layers[-1] = nn.Identity()                      # drop the classification layer
        self.encoder = encoder.requires_grad_(not freeze_encoder)
        self.freeze_encoder = freeze_encoder
        # LayerNorm keeps f at a fixed scale. Without it, a trained encoder makes f grow so fast
        # that tanh(W f + b) saturates: every image gets the same h_0 and the encoder's gradient
        # vanishes (Q1.2), so the model writes one caption for all images.
        self.feature_norm = nn.LayerNorm(feature_dim)
        self.init_hidden = nn.Linear(feature_dim, hidden_dim)   # image features -> h_0
        self.embedding = nn.Embedding(vocab_size, embed_dim)    # token id -> x_t
        self.gru = nn.GRU(embed_dim, hidden_dim, batch_first=True)
        self.dropout = nn.Dropout(dropout)
        self.output = nn.Linear(hidden_dim, vocab_size)         # h_t -> one score per token

    def train(self, mode=True):
        super().train(mode)
        if self.freeze_encoder:
            self.encoder.eval()        # a frozen encoder always runs as at test time
        return self

    def start(self, images):
        """The first GRU state h_0 (1, B, hidden_dim), computed from the images (B, 3, 64, 64)."""
        f = self.feature_norm(self.encoder(images))
        return torch.tanh(self.init_hidden(f)).unsqueeze(0)

    def forward(self, images, tokens):
        """Teacher forcing: the GRU reads the true tokens (B, T) and returns, at every position,
        the scores (B, T, vocab_size) of the token that comes next."""
        x = self.dropout(self.embedding(tokens))                # (B, T, embed_dim)
        outputs, _ = self.gru(x, self.start(images))            # (B, T, hidden_dim): h_1 ... h_T
        return self.output(self.dropout(outputs))

    def step(self, tokens, h):
        """One generation step: the previous tokens (B,) and the state h (1, B, hidden_dim) ->
        the scores (B, vocab_size) of the next token, and the new state."""
        x = self.dropout(self.embedding(tokens)).unsqueeze(1)   # (B, 1, embed_dim)
        output, h = self.gru(x, h)                              # (B, 1, hidden_dim)
        return self.output(self.dropout(output.squeeze(1))), h
