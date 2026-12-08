# Q3.2: the captioner, in the style of Show and Tell (Vinyals et al., 2015).
# An image encoder (a Part 2 classifier without its output layer) turns the image into features f.
# A GRU decoder starts from h_0 = tanh(W LayerNorm(f) + b) and writes the caption one token at a time.

import torch
from torch import nn


# Image encoder + GRU decoder.
class Captioner(nn.Module):

    # `encoder` is a Part 2 model; its output layer is removed so it returns the image features.
    # With freeze_encoder=True the encoder is not trained and always runs in eval mode (Q3.3).
    def __init__(self, encoder, vocab_size, embed_dim=256, hidden_dim=512, dropout=0.3,
                 freeze_encoder=False):
        super().__init__()

        # replace the classification layer by the identity: the encoder now returns the features
        feature_dim = encoder.layers[-1].in_features
        encoder.layers[-1] = nn.Identity()
        if freeze_encoder:
            encoder.requires_grad_(False)
        else:
            encoder.requires_grad_(True)
        self.encoder = encoder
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

    # Switch to train mode, but a frozen encoder always stays in eval mode.
    def train(self, mode=True):
        super().train(mode)
        if self.freeze_encoder:
            self.encoder.eval()
        return self

    # The first GRU state h_0 (1, B, hidden_dim) of a batch of images (B, 3, 64, 64).
    def start(self, images):
        features = self.encoder(images)
        f = self.feature_norm(features)
        h0 = torch.tanh(self.init_hidden(f))
        return h0.unsqueeze(0)

    # Teacher forcing: read the true tokens (B, T) and return the scores (B, T, vocab_size) of the next token.
    def forward(self, images, tokens):
        x = self.dropout(self.embedding(tokens))      # (B, T, embed_dim)
        h0 = self.start(images)
        outputs, _ = self.gru(x, h0)                  # (B, T, hidden_dim): h_1 ... h_T
        return self.output(self.dropout(outputs))

    # One generation step: previous tokens (B,) and state h -> scores (B, vocab_size) and the new state.
    def step(self, tokens, h):
        x = self.dropout(self.embedding(tokens))
        x = x.unsqueeze(1)                            # (B, 1, embed_dim)
        output, h = self.gru(x, h)                    # (B, 1, hidden_dim)
        output = output.squeeze(1)
        scores = self.output(self.dropout(output))
        return scores, h
