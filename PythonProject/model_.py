import torch.nn as nn

class MLP(nn.Module):
    def __init__(self, hidden_sizes=(30,), activation="tanh"):
        super().__init__()
        act_map = {"tanh": nn.Tanh, "relu": nn.ReLU}
        if activation not in act_map:
            raise ValueError("activation must be 'tanh' or 'relu'")

        layers = []
        in_dim = 2
        for h in hidden_sizes:
            layers += [nn.Linear(in_dim, h), act_map[activation]()]
            in_dim = h
        layers += [nn.Linear(in_dim, 1)]  # logits

        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x).squeeze(1)
