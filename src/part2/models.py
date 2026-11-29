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


MODELS = {"mlp": MLP}


def build_model(spec):
    """Build a model from a spec dict: "name" picks the class, the other keys are its arguments."""
    kwargs = dict(spec)          # copy, so that we don't modify the caller's dict
    name = kwargs.pop("name")
    return MODELS[name](**kwargs)
