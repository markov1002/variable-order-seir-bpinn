import math

import numpy as np
from scipy.interpolate import BSpline
import torch


def basis(time, end, degree, coefficients):
    internal = np.linspace(0, end, coefficients - degree + 1)[1:-1]
    knots = np.r_[[0.] * (degree + 1), internal, [end] * (degree + 1)]
    matrix = BSpline.design_matrix(time, knots, degree, extrapolate=False).toarray()
    left, right = time == 0, time == end
    matrix[left | right] = 0
    matrix[left, 0] = 1
    matrix[right, -1] = 1
    return torch.from_numpy(matrix)


def logit_between(value, bounds):
    lower, upper = bounds
    return math.log((value - lower) / (upper - value))


def bounded(raw, bounds):
    lower, upper = bounds
    return lower + (upper - lower) * raw.sigmoid()
