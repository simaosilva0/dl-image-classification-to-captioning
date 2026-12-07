"""Part 2 models. Each model is built from a plain dict (a "model spec"), so that a results JSON
is enough to rebuild it:

    build_model({"name": "mlp", "depth": 2, "width": 512, "activation": "relu", "dropout": 0.2})

To add a model (e.g. the CNN in Q2.5), write its class and add it to MODELS.
"""

from torch import nn

ACTIVATIONS = {"relu": nn.ReLU, "tanh": nn.Tanh, "sigmoid": nn.Sigmoid, "gelu": nn.GELU}


class MLP(nn.Module):
    """Multi-layer perceptron on flattened images.

    Args:
        depth: number of hidden layers; 0 gives a linear classifier (multinomial logistic
            regression: logits = W x + b)
        width: number of units in every hidden layer (ignored when depth = 0)
        activation: a key of ACTIVATIONS
        dropout: dropout probability after every hidden activation (0 = no dropout)
        in_features: input size, 3 * 64 * 64 for COCO-Dominant10-64
        num_classes: number of outputs (logits)

    Input: (B, 3, 64, 64) or (B, in_features). Output: logits (B, num_classes).
    """

    def __init__(self, depth=0, width=256, activation="relu", dropout=0.0,
                 in_features=3 * 64 * 64, num_classes=10):
        super().__init__()
        layers = [nn.Flatten()]                  # (B, 3, 64, 64) -> (B, 12288)
        features = in_features
        for _ in range(depth):
            layers.append(nn.Linear(features, width))
            layers.append(ACTIVATIONS[activation]())
            if dropout > 0:
                layers.append(nn.Dropout(dropout))
            features = width
        layers.append(nn.Linear(features, num_classes))   # output layer, no activation
        self.layers = nn.Sequential(*layers)

    def forward(self, x):
        return self.layers(x)


class CNN(nn.Module):
    """Small convolutional network (Q2.5).

    Each block is conv k x k (padding (k-1)/2, keeps the size) -> activation -> pooling 2x2
    (halves the size), except the last block, which has no pooling. Then global average pooling
    (one number per channel: the average over all positions) and a linear output layer.

        e.g. channels (32, 64, 128, 256):
        (B, 3, 64, 64) -> block 1 -> (B, 32, 32, 32) -> block 2 -> (B, 64, 16, 16)
                       -> block 3 -> (B, 128, 8, 8)  -> block 4 -> (B, 256, 8, 8)
                       -> global average pooling -> (B, 256) -> linear -> (B, 10)

    Args:
        channels: output channels of each conv block (its length is the number of blocks)
        activation: a key of ACTIVATIONS used after every convolution, or a list with one key
            per block (e.g. ["tanh", "relu", "relu", "relu"])
        kernel_size: odd size of the square convolution kernels (3 or 5)
        pool: "max" or "avg", the 2x2 pooling after each block but the last
        dropout: dropout probability before the output layer (0 = no dropout)
        padding_mode: "zeros" (default) or "circular": the border is filled with the pixels of the
            opposite side, so each convolution is exactly the circulant matrix of Q1.1
        num_classes: number of outputs (logits)
    """

    def __init__(self, channels=(16, 32, 64, 128), activation="relu", kernel_size=3, pool="max",
                 dropout=0.0, padding_mode="zeros", num_classes=10):
        super().__init__()
        activations = [activation] * len(channels) if isinstance(activation, str) else activation
        pooling = {"max": nn.MaxPool2d, "avg": nn.AvgPool2d}[pool]
        layers = []
        in_channels = 3                                       # RGB
        for i, out_channels in enumerate(channels):
            layers.append(nn.Conv2d(in_channels, out_channels, kernel_size,
                                    padding=(kernel_size - 1) // 2, padding_mode=padding_mode))
            layers.append(ACTIVATIONS[activations[i]]())
            if i < len(channels) - 1:                         # no pooling after the last block
                layers.append(pooling(2))
            in_channels = out_channels
        layers.append(nn.AdaptiveAvgPool2d(1))                # global average pooling: (B, C, 1, 1)
        layers.append(nn.Flatten())                           # (B, C)
        if dropout > 0:
            layers.append(nn.Dropout(dropout))
        layers.append(nn.Linear(in_channels, num_classes))   # output layer, no activation
        self.layers = nn.Sequential(*layers)

    def forward(self, x):
        return self.layers(x)


MODELS = {"mlp": MLP, "cnn": CNN}


def build_model(spec):
    """Build a model from a spec dict: "name" picks the class, the other keys are its arguments."""
    kwargs = dict(spec)          # copy, so that we don't modify the caller's dict
    name = kwargs.pop("name")
    return MODELS[name](**kwargs)
