import math

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .caputo import CaputoL1
from .dynamics import rhs
from .io import MODELS
from .splines import basis, bounded, logit_between
from .state_network import StateNetwork


class SEIRPINN(nn.Module):
    def __init__(self, model, config):
        super().__init__()
        if model not in MODELS:
            raise ValueError(f"Unknown model {model}")
        self.kind, self.config = model, config
        self.state = StateNetwork(config)
        h, end = config["physics_step"], config["end"]
        intervals = round(end / h)
        grid = np.linspace(0, end, intervals + 1)
        self.register_buffer("time", torch.from_numpy(grid), persistent=False)
        self.register_buffer("beta_basis", basis(grid, end, config["spline_degree"], config["beta_coefficients"]), persistent=False)
        beta_raw = math.log(math.expm1(config["beta_initial"] - config["beta_floor"]))
        self.beta_raw = nn.Parameter(torch.full((config["beta_coefficients"],), beta_raw, dtype=torch.float64))
        if model != "M0":
            alpha_raw = logit_between(config["alpha_initial"], config["alpha_bounds"])
            shape = () if model == "M1" else (config["alpha_coefficients"],)
            self.alpha_raw = nn.Parameter(torch.full(shape, alpha_raw, dtype=torch.float64))
            self.caputo = CaputoL1(intervals, h)
        if model == "M2":
            self.register_buffer("alpha_basis", basis(grid, end, config["spline_degree"], config["alpha_coefficients"]), persistent=False)

    def beta(self):
        return self.beta_basis @ (F.softplus(self.beta_raw) + self.config["beta_floor"])

    def alpha(self):
        if self.kind == "M0":
            return torch.ones_like(self.time)
        coefficients = bounded(self.alpha_raw, self.config["alpha_bounds"])
        if self.kind == "M1":
            return coefficients.expand_as(self.time)
        return self.alpha_basis @ coefficients

    def physics(self, train=True):
        if self.kind == "M0":
            # Rows are independent, so a unit tangent on every input gives
            # the derivative of each row with respect to its own time.
            states, tangent = torch.func.jvp(self.state, (self.time,), (torch.ones_like(self.time),))
            derivative = tangent[1:]
        else:
            states = self.state(self.time)
            alpha = self.alpha()
            derivative = self.caputo(states, alpha[0] if self.kind == "M1" else alpha[1:])
        residuals = derivative - rhs(states[1:], self.beta()[1:], self.config["sigma"], self.config["gamma"], torch.stack)
        return states, residuals
