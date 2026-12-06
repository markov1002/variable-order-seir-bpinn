import math

import torch
from torch import nn


class CaputoL1(nn.Module):
    """Uniform-grid L1 with one order per evaluation row or one shared order."""

    def __init__(self, intervals, step):
        super().__init__()
        lag = torch.arange(intervals)
        row_lag = lag[:, None] - lag[None, :]
        positive = row_lag >= 0
        index = row_lag.clamp_min(0)
        safe_lag = (lag + 1).clamp_min(2).to(torch.float64)
        log_lag = safe_lag.log()
        log_ratio = torch.log1p(-safe_lag.reciprocal())
        log_lag[0] = log_ratio[0] = 0.0
        self.register_buffer("positive", positive, persistent=False)
        self.register_buffer("log_lag", log_lag, persistent=False)
        self.register_buffer("log_ratio", log_ratio, persistent=False)
        self.register_buffer("row_log_lag", log_lag[index], persistent=False)
        self.register_buffer("row_log_ratio", log_ratio[index], persistent=False)
        self.log_step = math.log(step)
        self.fft_size = 1 << (2 * intervals - 2).bit_length()

    def forward(self, x, alpha):
        exponent = 1 - alpha
        scale = torch.exp(-alpha * self.log_step - torch.lgamma(1 + exponent))
        delta = x[1:] - x[:-1]
        if alpha.ndim == 0:
            coefficients = -torch.exp(exponent * self.log_lag) * torch.expm1(exponent * self.log_ratio)
            # Zero padding yields the linear causal convolution, including
            # every available past increment at every evaluation time.
            kernel = torch.fft.rfft(coefficients, n=self.fft_size)
            signal = torch.fft.rfft(delta.T.contiguous(), n=self.fft_size)
            history = torch.fft.irfft(signal * kernel, n=self.fft_size)[:, :len(delta)].T
        else:
            exponent = exponent[:, None]
            weights = -torch.exp(exponent * self.row_log_lag) * torch.expm1(exponent * self.row_log_ratio)
            history = (weights * self.positive) @ delta
        # Lag zero in this indexing is the most recent interval. Its weight is exactly one.
        return scale.reshape(-1, 1) * (delta + history)
