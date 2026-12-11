# Part 4: a small Transformer decoder (Q4.1) and a pretrained image encoder (Q4.2).
# The Transformer is in the style of a tiny GPT-2: pre-LayerNorm blocks with causal self-attention
# over the caption, cross-attention to a grid of image features, and a feed-forward layer. The blocks
# are written here (the project forbids nn.TransformerDecoderLayer); only nn.MultiheadAttention is
# taken from PyTorch.

import torch
import torch.nn.functional as F
from torch import nn


# The image as a grid of feature vectors: the encoder without its pooling, flatten and output layer.
# Our Q2.5 CNN gives (B, 256, 8, 8), the ResNet below gives (B, 2048, 7, 7).
def grid_layers(encoder):
    layers = list(encoder.layers)
    # the last three layers are global average pooling, flatten and the output Linear
    if not isinstance(layers[-3], nn.AdaptiveAvgPool2d):
        raise ValueError("expected ... -> AdaptiveAvgPool2d -> Flatten -> Linear at the end")
    return nn.Sequential(*layers[:-3])


# One decoder block (pre-LayerNorm, as in GPT-2):
#   x = x + SelfAttention(LN(x))      causal: position t only sees positions <= t
#   x = x + CrossAttention(LN(x), image regions)
#   x = x + FeedForward(LN(x))
class DecoderBlock(nn.Module):

    def __init__(self, d_model, num_heads, ff_dim, dropout):
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.self_attention = nn.MultiheadAttention(d_model, num_heads, dropout=dropout, batch_first=True)
        self.norm2 = nn.LayerNorm(d_model)
        self.cross_attention = nn.MultiheadAttention(d_model, num_heads, dropout=dropout, batch_first=True)
        self.norm3 = nn.LayerNorm(d_model)
        self.feed_forward = nn.Sequential(
            nn.Linear(d_model, ff_dim),
            nn.GELU(),
            nn.Linear(ff_dim, d_model),
        )
        self.dropout = nn.Dropout(dropout)
        # the cross-attention weights of the last forward (B, T, regions), kept for the figures of Q4.1
        self.last_cross_attention = None

    def forward(self, x, memory, causal_mask):
        h = self.norm1(x)
        h, _ = self.self_attention(h, h, h, attn_mask=causal_mask, need_weights=False)
        x = x + self.dropout(h)

        h = self.norm2(x)
        # weights averaged over the heads: (B, T, regions)
        h, weights = self.cross_attention(h, memory, memory, need_weights=True)
        self.last_cross_attention = weights.detach()
        x = x + self.dropout(h)

        h = self.norm3(x)
        x = x + self.dropout(self.feed_forward(h))
        return x


# Image encoder + Transformer decoder. Same interface as part3.models.Captioner (forward, start,
# step_image, step), so part3/caption.py trains, decodes and evaluates it unchanged.
class TransformerCaptioner(nn.Module):

    def __init__(self, encoder, vocab_size, d_model=256, num_layers=3, num_heads=4, ff_dim=1024,
                 dropout=0.1, freeze_encoder=True, max_length=64):
        super().__init__()
        feature_dim = encoder.layers[-1].in_features
        self.encoder = grid_layers(encoder)
        self.encoder.requires_grad_(not freeze_encoder)
        self.freeze_encoder = freeze_encoder

        # number of image regions (8 x 8 = 64 for our CNN), found with one dummy image
        with torch.no_grad():
            grid = self.encoder.eval()(torch.zeros(1, 3, 64, 64))
        self.grid_size = (grid.shape[2], grid.shape[3])
        num_regions = grid.shape[2] * grid.shape[3]

        # image regions -> memory: LayerNorm and a Linear to d_model, plus a learned position per region
        self.feature_norm = nn.LayerNorm(feature_dim)
        self.image_input = nn.Linear(feature_dim, d_model)
        self.region_position = nn.Parameter(torch.zeros(1, num_regions, d_model))

        # tokens -> d_model, plus a learned position per caption position
        self.embedding = nn.Embedding(vocab_size, d_model)
        self.token_position = nn.Parameter(torch.zeros(1, max_length, d_model))
        self.dropout = nn.Dropout(dropout)

        self.blocks = nn.ModuleList()
        for _ in range(num_layers):
            self.blocks.append(DecoderBlock(d_model, num_heads, ff_dim, dropout))
        self.final_norm = nn.LayerNorm(d_model)
        self.output = nn.Linear(d_model, vocab_size)

        nn.init.normal_(self.region_position, std=0.02)
        nn.init.normal_(self.token_position, std=0.02)

    # Switch to train mode, but a frozen encoder always stays in eval mode.
    def train(self, mode=True):
        super().train(mode)
        if self.freeze_encoder:
            self.encoder.eval()
        return self

    # The memory the decoder attends to: one d_model vector per image region, (B, regions, d_model).
    def encode(self, images):
        grid = self.encoder(images)                  # (B, C, H, W)
        regions = grid.flatten(2).transpose(1, 2)    # (B, H*W, C), row by row
        return self.image_input(self.feature_norm(regions)) + self.region_position

    # Scores (B, T, vocab_size) of the next token at every position of `tokens` (B, T).
    def decode(self, tokens, memory):
        T = tokens.shape[1]
        x = self.dropout(self.embedding(tokens) + self.token_position[:, :T])
        # True above the diagonal = not allowed: position t cannot see t+1, t+2, ...
        causal_mask = torch.ones(T, T, dtype=torch.bool, device=tokens.device).triu(1)
        for block in self.blocks:
            x = block(x, memory, causal_mask)
        return self.output(self.final_norm(x))

    # Teacher forcing: read the true tokens (B, T) and return the scores of the next token.
    def forward(self, images, tokens):
        return self.decode(tokens, self.encode(images))

    # Generation state: the image memory and the tokens read so far (none yet).
    def start(self, images):
        memory = self.encode(images)
        no_tokens = torch.zeros(len(images), 0, dtype=torch.long, device=images.device)
        return (memory, no_tokens)

    # The image only enters through the memory (cross-attention).
    def step_image(self, images):
        return None

    # One generation step: add the previous tokens (B,) to the prefix, run the decoder over the whole
    # prefix and return the scores of the next token (B, vocab_size) and the new state.
    def step(self, tokens, state, image=None):
        memory, prefix = state
        prefix = torch.cat([prefix, tokens.unsqueeze(1)], dim=1)
        scores = self.decode(prefix, memory)[:, -1]
        return scores, (memory, prefix)

    # Cross-attention of the last block for the last decode call: (B, T, H, W), averaged over heads.
    def cross_attention_maps(self):
        weights = self.blocks[-1].last_cross_attention
        return weights.view(weights.shape[0], weights.shape[1], *self.grid_size)


# A torchvision ResNet pretrained on ImageNet (Q4.2), built so that it looks like our Part 2 models:
# self.layers ends with AdaptiveAvgPool2d -> Flatten -> Linear, so the GRU captioner (pooled features)
# and the Transformer captioner (the 7 x 7 grid) use it like our CNN. The images come standardized
# with our training statistics; the first layer undoes that, applies the ImageNet statistics and
# resizes them from 64 x 64 to 224 x 224, the size the ResNet was trained on.
class ImageNetInput(nn.Module):

    def __init__(self, mean, std, size):
        super().__init__()
        self.register_buffer("our_mean", mean.view(1, 3, 1, 1))
        self.register_buffer("our_std", std.view(1, 3, 1, 1))
        self.register_buffer("imagenet_mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("imagenet_std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))
        self.size = size

    def forward(self, x):
        x = x * self.our_std + self.our_mean                       # back to pixels in [0, 1]
        x = (x - self.imagenet_mean) / self.imagenet_std
        return F.interpolate(x, size=self.size, mode="bilinear", align_corners=False)


# The convolutional part of the ResNet, run in half precision (float16) on the GPU: about 2-3 times
# faster on our RTX 3060 Ti. The weights are frozen, so this only changes the rounding of the features.
class HalfPrecision(nn.Module):

    def __init__(self, body):
        super().__init__()
        self.body = body

    def forward(self, x):
        with torch.autocast("cuda", dtype=torch.float16, enabled=x.is_cuda):
            y = self.body(x)
        return y.float()


# A torchvision ResNet pretrained on ImageNet, laid out like our CNN (ending in a placeholder linear
# layer), so the captioners can use it as their image encoder.
class PretrainedResNet(nn.Module):

    def __init__(self, name, mean, std, size=224):
        super().__init__()
        import torchvision
        if name == "resnet18":
            resnet = torchvision.models.resnet18(weights=torchvision.models.ResNet18_Weights.IMAGENET1K_V1)
        elif name == "resnet50":
            resnet = torchvision.models.resnet50(weights=torchvision.models.ResNet50_Weights.IMAGENET1K_V2)
        else:
            raise ValueError(f"unknown pretrained encoder {name!r}")
        feature_dim = resnet.fc.in_features
        self.layers = nn.Sequential(
            ImageNetInput(mean, std, size),
            HalfPrecision(nn.Sequential(resnet.conv1, resnet.bn1, resnet.relu, resnet.maxpool,
                                        resnet.layer1, resnet.layer2, resnet.layer3, resnet.layer4)),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(feature_dim, 10),    # placeholder output layer, removed by the captioners
        )

    def forward(self, x):
        return self.layers(x)
