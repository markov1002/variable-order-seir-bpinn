"""Italy Stage 3 EqWeight M3 extension and single-run deterministic MAP."""
import argparse
import json
import os
from pathlib import Path
import sys
import time
from types import SimpleNamespace

for thread_setting in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[thread_setting] = "1"
sys.dont_write_bytecode = True

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
INPUT = ROOT.parents[1] / "Revision_Stage3_EqWeight/stage3_eqweight_hpc"
MAP_INPUT = ROOT / "inputs" / "eqweight_map"
sys.path.insert(0, str(INPUT))

from src.fix1.common import digest, load, write_csv, write_json
from src.fix1.diagnostics import export_diagnostics
from src.fix1.model import RealModel, gaussian_nll
from src.fix1.train import assess, read_checkpoint, save_pt
from src.fix1.v5_reference import second_diff
from src.windows import STAGE, Task, training_window

SETTINGS = json.loads((ROOT / "m3_settings.json").read_text(encoding="utf-8"))


def formal_model(label):
    name = f"Italy_{label}"
    vendor, dates, _, counts, _ = load(name)
    task = Task("Italy", label, 1, vendor.T, STAGE["map_seed"] + 1, 0)
    model = RealModel(*training_window(task, vendor.T, dates, counts))
    archive = MAP_INPUT / name / "map"
    checkpoint = read_checkpoint(archive / "best_map.pt", model, "best")
    if checkpoint["smoke"]:
        raise ValueError(f"Unexpected smoke checkpoint: {name}")
    summary = json.loads((archive / "metrics.json").read_text(encoding="utf-8"))
    if abs(checkpoint["best_loss"] - summary["best_loss"]) > 1e-8:
        raise ValueError(f"Checkpoint and formal MAP metrics differ: {name}")
    return model, checkpoint, summary


class TimeVaryingRemoval(RealModel):
    def __init__(self, base):
        cfg = SimpleNamespace(**(vars(base.cfg) | {"name": "Italy_M3"}))
        super().__init__(cfg, base.dates, base.t_obs_all.numpy(), base.counts, base.config_sha)
        self.Kg = SETTINGS["gamma_basis_count"]
        self.slices["g"] = (self.D, self.D + self.Kg)
        self.D += self.Kg
        self.Bg_col = self.basis(self.t_col[1:], self.Kg)
        self.d2g = torch.from_numpy(second_diff(self.Kg))
        if self.gamma != SETTINGS["gamma_reference_per_day"]:
            raise ValueError("M3 reference must equal formal M0 gamma")

    def gamma_values(self, parts, basis):
        return basis @ (self.gamma * parts["g"].exp())

    def physical(self, parts, create_graph=True):
        residual = super().physical(parts, create_graph)
        infectious = self.state(parts, self.t_col[1:])[:, 2]
        delta = (self.gamma_values(parts, self.Bg_col) - self.gamma) * infectious
        zero = torch.zeros_like(delta)
        return residual + torch.stack((zero, zero, delta, -delta), dim=1)

    def terms(self, theta):
        terms = super().terms(theta)
        g = self.unpack(theta)["g"]
        terms["gamma_level_prior"] = 0.5 * (g / SETTINGS["gamma_log_coefficient_sd"]).square().sum()
        terms["gamma_smooth_prior"] = 0.5 * ((self.d2g @ g) / SETTINGS["gamma_log_second_difference_sd"]).square().sum()
        return terms


def observation_details(model, theta):
    p = model.unpack(theta)
    mean = model.state(p, model.t_obs)[:, model.obs_idx]
    sd = model.noise(p, mean)
    return torch.cat((mean, sd, gaussian_nll(model.y_obs, mean, sd)), dim=1)


def validate_initialization(base, m3, original, theta, formal_summary):
    assert torch.equal(base.t_col, m3.t_col)
    assert torch.equal(base.t_obs_all, m3.t_obs_all)
    assert np.array_equal(base.counts, m3.counts)
    cfg, _, _, _, _ = load("Italy_M2")
    for field in ("width_u", "depth_u", "n_beta_basis", "sigma", "col_h", "col_tg", "col_ng", "col_r",
                  "p_lo", "p_hi", "e0_mode", "w_phys", "sigma_f", "w_reg", "dtype"):
        if getattr(cfg, field) != getattr(base.cfg, field):
            raise ValueError(f"M0/M2 config differs in {field}")
    assert cfg.n_alpha_basis == m3.Kg == 8 and cfg.n_beta_basis == m3.Kb == 20
    assert m3.cfg.adam_schedule == [[11000, 0.002], [8000, 0.0005]] and m3.cfg.lbfgs_max == 6000
    assert np.all(m3.Bg_col.numpy() >= 0.0)
    np.testing.assert_allclose(m3.Bg_col.numpy().sum(1), 1.0, rtol=0, atol=1e-14)
    with torch.no_grad():
        err_obs = (observation_details(base, original) - observation_details(m3, theta)).abs().max().item()
        err_gamma = (m3.gamma_values(m3.unpack(theta), m3.Bg_col) - base.gamma).abs().max().item()
    err_res = (base.physical(base.unpack(original), False) - m3.physical(m3.unpack(theta), False)).abs().max().item()
    base_status, base_grad = assess(base, original.clone().requires_grad_())
    m3_status, m3_grad = assess(m3, theta.clone().requires_grad_())
    err_terms = max(abs(m3_status[k] - base_status[k]) for k in formal_summary["loss_terms"])
    err_archived = max(abs(base_status[k] - val) for k, val in formal_summary["loss_terms"].items())
    err_grad = (base_grad - m3_grad[:base.D]).abs().max().item()
    gamma_grad_norm = m3_grad[base.D:].norm().item()
    assert err_obs == 0 and err_res < 1e-16 and err_gamma < 1e-15
    assert err_terms < 1e-9 and err_archived < 1e-8 and err_grad < 1e-7 and gamma_grad_norm > 0
    return dict(status="PASS", derivative_operator="formal integer M0 autograd", max_gamma_error=err_gamma,
                max_means_sd_pointwise_nll_error=err_obs, max_physics_residual_error=err_res,
                max_shared_objective_term_error=err_terms, max_archived_m0_term_error=err_archived,
                max_shared_gradient_error=err_grad, gamma_gradient_l2=gamma_grad_norm,
                initial_gamma_prior=m3_status["gamma_level_prior"] + m3_status["gamma_smooth_prior"],
                initial_loss=m3_status["loss"])


def train(model, theta0, out, config_hash):
    """Follow the formal full-joint Adam / strong-Wolfe L-BFGS loop and tolerances."""
    cfg = model.cfg
    out.mkdir()
    theta = torch.nn.Parameter(theta0.clone())
    adam = torch.optim.Adam([theta], lr=cfg.adam_schedule[0][1])
    lbfgs = torch.optim.LBFGS([theta], lr=1.0, max_iter=1, max_eval=20, history_size=cfg.lbfgs_history,
                             tolerance_grad=cfg.tolerance_grad, tolerance_change=cfg.tolerance_change,
                             line_search_fn="strong_wolfe")
    started = time.monotonic()
    best_loss, best_step = float("inf"), 0
    best_theta = theta0.clone()
    history = []

    def record(step, stage, status):
        nonlocal best_loss, best_step, best_theta
        if status["loss"] < best_loss:
            best_loss, best_step, best_theta = status["loss"], step, theta.detach().clone()
        history.append(dict(step=step, stage=stage, **status))
        if step % cfg.checkpoint_every == 0:
            save_history()
            save_pt(out / "best_map.pt", checkpoint(best_theta, "best"))
            print(f"Italy_M3 {stage} {step} loss={status['loss']:.10g} grad_inf={status['grad_inf']:.4g}", flush=True)

    def checkpoint(vector, kind):
        return dict(format="it-eqweight-m3-map-v1", kind=kind, theta=vector.clone(),
                    configuration_sha256=config_hash, data_sha256=cfg.data_sha256, layout=dict(model.slices),
                    best_loss=best_loss, best_step=best_step)

    def save_history():
        write_csv(out / "loss_history.csv", [list(history[0])] + [list(row.values()) for row in history])

    current, grad = assess(model, theta)
    record(0, "initial", current)
    a_step, b_step = 0, 0
    for steps, learning_rate in cfg.adam_schedule:
        adam.param_groups[0]["lr"] = learning_rate
        for _ in range(steps):
            theta.grad = grad
            adam.step()
            a_step += 1
            current, grad = assess(model, theta)
            record(a_step, "adam", current)

    def closure():
        status, gradient = assess(model, theta)
        theta.grad = gradient
        return theta.new_tensor(status["loss"])

    termination = "max_iterations"
    while b_step < cfg.lbfgs_max:
        if current["grad_inf"] <= cfg.tolerance_grad:
            termination = "converged_gradient"
            break
        before = theta.detach().clone()
        loss_before = current["loss"]
        lbfgs.step(closure)
        b_step += 1
        current, _ = assess(model, theta)
        record(a_step + b_step, "lbfgs", current)
        if current["grad_inf"] <= cfg.tolerance_grad:
            termination = "converged_gradient"
            break
        if float((theta.detach() - before).abs().max()) <= cfg.tolerance_change and abs(current["loss"] - loss_before) <= cfg.tolerance_change:
            termination = "stalled_above_gradient_tolerance"
            break
    elapsed = time.monotonic() - started
    best_status, _ = assess(model, best_theta.clone().requires_grad_())
    timing = dict(adam_steps=a_step, lbfgs_steps=b_step, best_step=best_step, elapsed_seconds=elapsed,
                  termination=termination, converged=termination == "converged_gradient",
                  final_grad_inf=current["grad_inf"], final_grad_l2=current["grad_l2"],
                  best_grad_inf=best_status["grad_inf"], best_grad_l2=best_status["grad_l2"],
                  lbfgs_function_evaluations=lbfgs.state[theta].get("func_evals", 0),
                  lbfgs_internal_iterations=lbfgs.state[theta].get("n_iter", 0))
    save_history()
    save_pt(out / "best_map.pt", checkpoint(best_theta, "best") | {"optimization": timing})
    save_pt(out / "final_map.pt", checkpoint(theta.detach(), "final") | {"optimization": timing})
    export_diagnostics(model, best_theta, out, timing, smoke=False)
    write_json(out / "finished.json", timing)
    print(f"Italy_M3 completed in {elapsed:.2f} seconds: {termination}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preflight", action="store_true")
    parser.add_argument("--output", type=Path, default=ROOT / "map")
    args = parser.parse_args()
    torch.set_num_threads(SETTINGS["pytorch_threads"])
    torch.set_num_interop_threads(1)
    base, checkpoint, summary = formal_model("M0")
    torch.manual_seed(base.cfg.seed)
    m3 = TimeVaryingRemoval(base)
    original = checkpoint["theta"]
    theta = torch.cat((original, original.new_zeros(m3.Kg)))
    checks = validate_initialization(base, m3, original, theta, summary)
    write_json(ROOT / "m0_equivalence.json", checks)
    config = dict(formal_eqweight=vars(base.cfg), extension=SETTINGS, model_name="Italy_M3",
                  gamma_basis="positive cubic B-spline with gamma coefficients = gamma_reference * exp(g)",
                  initialization="official Stage 3 EqWeight Italy_M0 best_map.pt plus eight zeros",
                  initializer_sha256=digest(MAP_INPUT / "Italy_M0" / "map" / "best_map.pt"),
                  formal_m0_configuration_sha256=base.config_sha,
                  theta_layout=dict(m3.slices), dtype="float64", device="cpu", seed=base.cfg.seed,
                  local_torch_version=str(torch.__version__), numpy_version=np.__version__)
    write_json(ROOT / "M3_Complete_Config.json", config)
    print(json.dumps(checks), flush=True)
    if not args.preflight:
        train(m3, theta, args.output, digest(ROOT / "M3_Complete_Config.json"))


if __name__ == "__main__":
    main()
