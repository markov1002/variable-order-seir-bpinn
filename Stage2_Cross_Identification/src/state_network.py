import torch
from torch import nn

from .splines import bounded, logit_between


class StateNetwork(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.end = config["end"]
        self.bounds = config["gate_bounds"]
        width = config["network_width"]
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(config["training_seed"])
            self.layers = nn.Sequential(
                nn.Linear(1, width, dtype=torch.float64), nn.Tanh(),
                nn.Linear(width, width, dtype=torch.float64), nn.Tanh(),
                nn.Linear(width, 4, dtype=torch.float64),
            )
            for layer in self.layers:
                if isinstance(layer, nn.Linear):
                    nn.init.xavier_uniform_(layer.weight)
                    nn.init.zeros_(layer.bias)
        self.gate_raw = nn.Parameter(torch.tensor(logit_between(config["gate_initial"], self.bounds), dtype=torch.float64))
        self.register_buffer("initial", torch.tensor(config["initial"], dtype=torch.float64))

    def forward(self, time):
        u = time[:, None] / self.end
        safe_u = torch.where(u > 0, u, 1.0)
        gate = torch.where(u > 0, safe_u.pow(bounded(self.gate_raw, self.bounds)), 0.0)
        probabilities = self.layers(u).softmax(dim=-1)
        return (1 - gate) * self.initial + gate * probabilities
