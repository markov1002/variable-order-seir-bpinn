import math

import numpy as np
import torch
from scipy.special import gamma

from .caputo import CaputoL1
from .io import DATA, DATASETS, MODELS, RESULTS, write_json
from .losses import objective, observation_file, observations
from .pinn_model import SEIRPINN
from .dynamics import rhs
from .splines import bounded


def require(condition, message):
    if not condition:
        raise AssertionError(message)


def mathematical_checks(config, manifest, device):
    analytical = {"constant": [], "variable": []}
    limits = []
    for h in (0.5, 0.25, 0.125):
        t = torch.arange(0, 8 + h, h, dtype=torch.float64, device=device)
        x = t[:, None].square()
        l1 = CaputoL1(len(t) - 1, h).to(device)
        for name, alpha in (("constant", t.new_tensor(0.8)), ("variable", 0.8 - 0.12 * ((t[1:] - 4) / 2).tanh())):
            a = alpha.detach().cpu().numpy()
            exact = 2 / gamma(3 - a) * t[1:].cpu().numpy() ** (2 - a)
            prediction = l1(x, alpha).detach().cpu().numpy().ravel()
            analytical[name].append({"step": h, "rmse": float(np.sqrt(np.mean((prediction - exact)**2)))})
        backward = x.diff(dim=0) / h
        row = {"step": h, "backward_vs_continuous_rmse": float((backward[:, 0] - 2 * t[1:]).square().mean().sqrt())}
        errors = []
        for alpha in (0.99, 0.9999, 0.999999):
            order = t.new_tensor(alpha, requires_grad=True)
            estimate = l1(x, order)
            errors.append(float((estimate - backward).detach().square().mean().sqrt()))
            require(torch.isfinite(torch.autograd.grad(estimate.sum(), order)[0]), "Near-one order gradient")
        row["orders"] = [0.99, 0.9999, 0.999999]
        row["l1_vs_backward_rmse"] = errors
        row["l1_near_one_vs_continuous_rmse"] = float((estimate.detach()[:, 0] - 2 * t[1:]).square().mean().sqrt())
        require(errors[0] > errors[1] > errors[2] and errors[2] < 1e-4, "Integer-order limit")
        limits.append(row)
    for sequence in ([x["rmse"] for x in v] for v in analytical.values()):
        require(sequence[0] > sequence[1] > sequence[2], "Caputo grid refinement")
    require(all(a["l1_near_one_vs_continuous_rmse"] > b["l1_near_one_vs_continuous_rmse"] for a, b in zip(limits, limits[1:])),
            "Continuous integer limit under refinement")

    models = {name: SEIRPINN(name, config).to(device) for name in MODELS}
    reference = models["M0"]
    initialization = {}
    for name, model in models.items():
        same_state = all(torch.equal(x, y) for x, y in zip(reference.state.state_dict().values(), model.state.state_dict().values()))
        same_beta = torch.equal(reference.beta(), model.beta()) and torch.equal(reference.beta_raw, model.beta_raw)
        same_gate = torch.equal(reference.state.gate_raw, model.state.gate_raw)
        require(same_state and same_beta and same_gate, f"Fair initialization {name}")
        initialization[name] = {"state_bitwise_equal": same_state, "beta_bitwise_equal": same_beta, "gate_bitwise_equal": same_gate}
        matrices = [model.beta_basis] if name != "M2" else [model.beta_basis, model.alpha_basis]
        for matrix in matrices:
            identity = torch.eye(matrix.shape[1], dtype=matrix.dtype, device=device)
            require(matrix.min() >= 0 and torch.allclose(matrix.sum(1), torch.ones_like(model.time), atol=1e-14, rtol=0)
                    and torch.equal(matrix[[0, -1]], identity[[0, -1]]), "Spline basis and endpoints")
        states = model.state(model.time)
        require(torch.equal(states[0], model.state.initial) and states.min() >= 0
                and (states.sum(1) - 1).abs().max() < 1e-14 and model.beta().min() > 0, "State and beta constraints")
        require(torch.allclose(model.beta(), torch.full_like(model.time, config["beta_initial"]), atol=1e-14, rtol=0), "Beta initial value")
        expected_alpha = 1 if name == "M0" else config["alpha_initial"]
        require(torch.allclose(model.alpha(), torch.full_like(model.time, expected_alpha), atol=1e-14, rtol=0), "Alpha initial value")

    constant, variable = models["M1"], models["M2"]
    x = reference.state(reference.time)
    d1 = constant.caputo(x, constant.alpha()[0])
    d2 = variable.caputo(x, variable.alpha()[1:])
    equality_error = float((d1 - d2).detach().abs().max())
    require(equality_error < 1e-13, "M2 constant-spline reduction to M1")
    reverse_time = reference.time.detach().requires_grad_(True)
    reverse_states = reference.state(reverse_time)
    reverse = torch.stack([torch.autograd.grad(col.sum(), reverse_time, retain_graph=True)[0]
                           for col in reverse_states.T], dim=1)[1:]
    forward_states, forward = reference.physics()
    forward += rhs(forward_states[1:], reference.beta()[1:], config["sigma"], config["gamma"], torch.stack)
    ad_error = float((reverse - forward).detach().abs().max())
    require(ad_error < 1e-14, "Forward and reverse phase-time differentiation disagree")
    require(abs(float(bounded(reference.state.gate_raw.detach(), config["gate_bounds"])) - 1) < 1e-14, "Initial gate")

    gradient_checks = []
    small = dict(config, end=4.)
    for name in MODELS:
        model = SEIRPINN(name, small).to(device)
        idx = torch.arange(0, len(model.time), 4, device=device)
        y = model.state(model.time)[idx, 2:].detach() * 1.03
        obs = idx, y, small["noise"] * y.abs().clamp_min(small["observation_floor"])
        loss = objective(model, obs)[0]
        loss.backward()
        for key, param in model.named_parameters():
            grad = param.grad.detach().flatten().clone()
            require(torch.isfinite(grad).all(), f"Nonfinite gradient {name} {key}")
            sample = range(param.numel()) if key in ("alpha_raw", "beta_raw", "state.gate_raw") else [int(grad.abs().argmax())]
            errors = []
            for index in sample:
                with torch.no_grad():
                    flat = param.view(-1)
                    before = float(flat[index])
                    step = 2e-6
                    flat[index] = before + step
                    plus = float(objective(model, obs, train=False)[0])
                    flat[index] = before - step
                    minus = float(objective(model, obs, train=False)[0])
                    flat[index] = before
                finite_difference = (plus - minus) / (2 * step)
                analytical_grad = float(grad[index])
                error = abs(finite_difference - analytical_grad) / max(1, abs(analytical_grad), abs(finite_difference))
                require(error < 2e-6, f"Gradient mismatch {name} {key}[{index}]: {error}")
                errors.append(error)
            gradient_checks.append({"model": name, "parameter": key, "samples": len(errors), "max_scaled_error": max(errors)})

    paired_noise = None
    for data in DATASETS:
        observed = observations(data, config, manifest["files"][f"training/{data}.npz"], device)[1].cpu().numpy()
        truth_file = DATA / "evaluation" / f"{data}.npz"
        try:
            observation_file(truth_file, config, device)
        except ValueError:
            pass
        else:
            raise AssertionError("Training loader accepted evaluation truth")
        with np.load(truth_file, allow_pickle=False) as truth:
            epsilon = truth["paired_epsilon"]
            if paired_noise is None:
                paired_noise = epsilon
            require(np.array_equal(epsilon, paired_noise), "Noise pairing mismatch")
            states = truth["daily_state"][:, 2:]
            expected = np.maximum(0, states + config["noise"] * np.maximum(abs(states), config["observation_floor"]) * epsilon)
            expected[0] = states[0]
            require(np.array_equal(expected, observed), "Observation formula mismatch")

    write_json(RESULTS / "initialization_consistency.json", {"passed": True, "seed": config["training_seed"], "models": initialization})
    tests = {"passed": True, "analytical_caputo": analytical, "constant_reduction_max_abs": equality_error,
             "integer_limit": limits, "integer_autodiff_max_abs": ad_error, "gradient_checks": gradient_checks,
             "spline_and_state_constraints": True, "training_loader_rejects_truth": True,
             "paired_noise_and_formula": True, "device": str(device)}
    write_json(RESULTS / "mathematical_validation.json", tests)
    return tests
