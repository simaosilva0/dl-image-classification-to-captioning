# Q3.2: the captioner, in the style of Show and Tell (Vinyals et al., 2015).
# An image encoder (a Part 2 classifier without its output layer) turns the image into features f.
# A GRU decoder starts from h_0, computed from f (Q3.2 step 1), and writes the caption one token at a time.

import torch
from torch import nn


# Image encoder + GRU decoder.
class Captioner(nn.Module):

    # `encoder` is a Part 2 model; its output layer is removed so it returns the image features.
    # With freeze_encoder=True the encoder is not trained and always runs in eval mode (Q3.3).
    # init_hidden: "linear" (h_0 from a Linear of the features) or "none" (h_0 = the normalized
    # features, so hidden_dim must equal the feature size). init_activation: "tanh", "relu" or "none".
    # feature_norm: "layernorm" (f goes through a LayerNorm first) or "none" (f is used as it is).
    def __init__(self, encoder, vocab_size, embed_dim=256, hidden_dim=256, dropout=0.3,
                 freeze_encoder=False, init_hidden="linear", init_activation="none",
                 image_every_step=False, rnn="gru", feature_norm="layernorm"):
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

        # LayerNorm puts the features of every image at the same scale (mean 0, std 1), whatever the
        # encoder: features that are too small would give every image almost the same h_0, and
        # features that are too large would saturate the GRU gates.
        if feature_norm == "layernorm":
            self.feature_norm = nn.LayerNorm(feature_dim)
        elif feature_norm == "none":
            self.feature_norm = nn.Identity()
        else:
            raise ValueError(f"unknown feature_norm {feature_norm!r}")
        if init_hidden == "linear":
            self.init_hidden = nn.Linear(feature_dim, hidden_dim)   # image features -> h_0
        elif init_hidden == "none":
            if hidden_dim != feature_dim:
                raise ValueError(f"init_hidden 'none' needs hidden_dim = {feature_dim}")
            self.init_hidden = nn.Identity()
        else:
            raise ValueError(f"unknown init_hidden {init_hidden!r}")
        activations = {"tanh": nn.Tanh(), "relu": nn.ReLU(), "none": nn.Identity()}
        self.init_activation = activations[init_activation]
        self.embedding = nn.Embedding(vocab_size, embed_dim)    # token id -> x_t
        # image_every_step: the image also enters every step, next to the word embedding
        self.image_every_step = image_every_step
        gru_input = embed_dim
        if image_every_step:
            self.image_input = nn.Linear(feature_dim, feature_dim)   # image features -> step input
            gru_input = embed_dim + feature_dim
        # the recurrent layer: a GRU, or an LSTM (its cell state c_0 starts at zeros)
        self.rnn_type = rnn
        if rnn == "gru":
            self.gru = nn.GRU(gru_input, hidden_dim, batch_first=True)
        elif rnn == "lstm":
            self.gru = nn.LSTM(gru_input, hidden_dim, batch_first=True)
        else:
            raise ValueError(f"unknown rnn {rnn!r}")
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
        f = self.feature_norm(self.encoder(images))
        h0 = self.init_activation(self.init_hidden(f)).unsqueeze(0)
        if self.rnn_type == "lstm":
            return (h0, torch.zeros_like(h0))       # the LSTM state is (h, c)
        return h0

    # The image vector that enters every step (B, feature_dim), or None if the image is only in h_0.
    def step_image(self, images):
        if not self.image_every_step:
            return None
        return self.image_input(self.feature_norm(self.encoder(images)))

    # Teacher forcing: read the true tokens (B, T) and return the scores (B, T, vocab_size) of the next token.
    def forward(self, images, tokens):
        x = self.dropout(self.embedding(tokens))      # (B, T, embed_dim)
        if self.image_every_step:
            image = self.step_image(images)           # (B, feature_dim), the same at every step
            image = image.unsqueeze(1).expand(-1, x.shape[1], -1)
            x = torch.cat([x, image], dim=2)          # (B, T, embed_dim + feature_dim)
        h0 = self.start(images)
        outputs, _ = self.gru(x, h0)                  # (B, T, hidden_dim): h_1 ... h_T
        return self.output(self.dropout(outputs))

    # One generation step: previous tokens (B,) and state h -> scores (B, vocab_size) and the new state.
    # With the image at every step, pass image = step_image(images).
    def step(self, tokens, h, image=None):
        x = self.dropout(self.embedding(tokens))
        if self.image_every_step:
            x = torch.cat([x, image], dim=1)          # (B, embed_dim + feature_dim)
        x = x.unsqueeze(1)                            # (B, 1, embed_dim)
        output, h = self.gru(x, h)                    # (B, 1, hidden_dim)
        output = output.squeeze(1)
        scores = self.output(self.dropout(output))
        return scores, h
