import torch.nn as nn

class MLP(nn.Module):
    """Flattened CIFAR-10 MLP. hidden=(512,) is shallow-wide; (450,450) is deep-narrow."""
    def __init__(self, hidden=(512,), num_classes=10, dropout=0.0):
        super().__init__()
        layers = [nn.Flatten()]
        in_features = 3 * 32 * 32
        for width in hidden:
            layers.extend([nn.Linear(in_features, width), nn.ReLU()])
            if dropout:
                layers.append(nn.Dropout(dropout))
            in_features = width
        layers.append(nn.Linear(in_features, num_classes))
        self.network = nn.Sequential(*layers)

    def forward(self, x):
        return self.network(x)

def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
