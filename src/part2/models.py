# Part 2 models: the MLP (depth 0 is the linear classifier) and the CNN.
# Each model is built from a plain dict (a "model spec"), so a results JSON is enough to rebuild it:
#     build_model({"name": "mlp", "depth": 2, "width": 512, "activation": "relu", "dropout": 0.2})

from torch import nn

# activation functions a spec can ask for, by name
ACTIVATIONS = {"relu": nn.ReLU, "tanh": nn.Tanh, "sigmoid": nn.Sigmoid, "gelu": nn.GELU}

# pooling layers a CNN spec can ask for, by name
POOLINGS = {"max": nn.MaxPool2d, "avg": nn.AvgPool2d}


# Multi-layer perceptron on flattened images: (B, 3, 64, 64) -> logits (B, num_classes).
class MLP(nn.Module):

    # depth hidden layers of `width` units; depth 0 gives a linear classifier (W x + b).
    def __init__(self, depth=0, width=256, activation="relu", dropout=0.0,
                 in_features=3 * 64 * 64, num_classes=10):
        super().__init__()

        # (B, 3, 64, 64) -> (B, 12288)
        layers = [nn.Flatten()]

        # hidden layers: linear -> activation -> dropout (if any)
        features = in_features
        for i in range(depth):
            layers.append(nn.Linear(features, width))
            layers.append(ACTIVATIONS[activation]())
            if dropout > 0:
                layers.append(nn.Dropout(dropout))
            features = width

        # output layer, no activation
        layers.append(nn.Linear(features, num_classes))
        self.layers = nn.Sequential(*layers)

    # Logits of a batch of images.
    def forward(self, x):
        return self.layers(x)


# Small convolutional network (Q2.5): conv blocks, global average pooling, then a linear layer.
# e.g. channels (32, 64, 128, 256):
#   (B, 3, 64, 64) -> (B, 32, 32, 32) -> (B, 64, 16, 16) -> (B, 128, 8, 8) -> (B, 256, 8, 8)
#   -> global average pooling -> (B, 256) -> linear -> (B, 10)
class CNN(nn.Module):

    # One block per entry of `channels`: conv k x k -> activation -> 2x2 pooling (not after the last).
    # `activation` is one name for all blocks or a list with one name per block.
    # padding_mode "circular" fills the border with the opposite side (the circulant matrix of Q1.1).
    def __init__(self, channels=(16, 32, 64, 128), activation="relu", kernel_size=3, pool="max",
                 dropout=0.0, padding_mode="zeros", num_classes=10):
        super().__init__()

        # one activation name per block
        if isinstance(activation, str):
            activations = [activation] * len(channels)
        else:
            activations = activation

        # padding that keeps the image size (kernel_size is odd)
        padding = (kernel_size - 1) // 2

        layers = []
        in_channels = 3
        for i in range(len(channels)):
            out_channels = channels[i]
            layers.append(nn.Conv2d(in_channels, out_channels, kernel_size,
                                    padding=padding, padding_mode=padding_mode))
            layers.append(ACTIVATIONS[activations[i]]())
            # pooling halves the size, except after the last block
            if i < len(channels) - 1:
                layers.append(POOLINGS[pool](2))
            in_channels = out_channels

        # global average pooling: one number per channel, (B, C, H, W) -> (B, C)
        layers.append(nn.AdaptiveAvgPool2d(1))
        layers.append(nn.Flatten())
        if dropout > 0:
            layers.append(nn.Dropout(dropout))

        # output layer, no activation
        layers.append(nn.Linear(in_channels, num_classes))
        self.layers = nn.Sequential(*layers)

    # Logits of a batch of images.
    def forward(self, x):
        return self.layers(x)


# model classes a spec can ask for, by name
MODELS = {"mlp": MLP, "cnn": CNN}


# Build a model from a spec: "name" picks the class, the other keys are its arguments.
def build_model(spec):
    # copy the spec so the caller's dict is not changed
    arguments = dict(spec)
    name = arguments.pop("name")
    model_class = MODELS[name]
    return model_class(**arguments)
