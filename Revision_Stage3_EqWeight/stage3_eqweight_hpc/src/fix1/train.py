"""Restartable Adam and strong-Wolfe L-BFGS for the real-data MAP."""
import argparse
from pathlib import Path
import time

import torch

from .common import NAMES, ROOT, atomic, load, write_csv, write_json
from .model import ConditionalMAP, RealModel


def save_pt(path, payload):
    atomic(path, lambda temp: torch.save(payload, temp))


def read_checkpoint(path, model, kind):
    saved = torch.load(path, map_location="cpu", weights_only=True)
    if (saved["format"] != "real-seir-v5-map-v1" or saved["name"] != model.cfg.name
            or saved["configuration_sha256"] != model.config_sha or saved["data_sha256"] != model.cfg.data_sha256
            or saved["kind"] != kind or list(saved["layout"].items()) != list(model.slices.items())):
        raise ValueError(f"Incompatible checkpoint {path}")
    theta = saved["theta"]
    if theta.shape != (model.D,) or theta.dtype != torch.float64 or not torch.isfinite(theta).all():
        raise ValueError(f"Invalid parameters in {path}")
    return saved


def conditional_from_checkpoint(name, path, allow_smoke=False):
    model = RealModel(*load(name))
    checkpoint = read_checkpoint(Path(path), model, "best")
    if checkpoint["smoke"] and not allow_smoke:
        raise ValueError("A smoke checkpoint cannot initialize a formal posterior")
    conditional = ConditionalMAP(model, checkpoint["theta"])
    if not torch.equal(conditional.free, checkpoint["free_indices"]) or not torch.equal(conditional.fixed, checkpoint["fixed_indices"]):
        raise ValueError("Stored conditional block layout disagrees")
    if not torch.equal(conditional.reference, checkpoint["free_reference"]):
        raise ValueError("Stored conditional parameter reference disagrees")
    return conditional, checkpoint


def assess(model, theta):
    terms = model.terms(theta)
    total = sum(terms.values())
    if not torch.isfinite(total):
        raise FloatingPointError("Non-finite MAP objective")
    grad = torch.autograd.grad(total, theta)[0]
    if not torch.isfinite(grad).all():
        raise FloatingPointError("Non-finite MAP gradient")
    return dict(loss=float(total.detach()), grad_l2=float(grad.norm()), grad_inf=float(grad.abs().max()),
                **{key: float(value.detach()) for key, value in terms.items()}), grad


def train(name, out, smoke=False, pause_after=None, *, window=None):
    from .diagnostics import export_diagnostics

    cfg, dates, time_days, counts, config_sha = load(name) if window is None else window
    model = RealModel(cfg, dates, time_days, counts, config_sha)
    out.mkdir(parents=True, exist_ok=True)
    schedule = [(2, cfg.adam_schedule[0][1])] if smoke else cfg.adam_schedule
    lb_limit = 2 if smoke else cfg.lbfgs_max
    budget = [schedule, lb_limit]
    adam_limit = sum(steps for steps, _ in schedule)
    checkpoint = out / "progress.pt"
    done = out / "finished.json"
    inject = pause_after is not None
    if inject and not smoke:
        raise ValueError("Pause injection is only for smoke runs")
    ident = dict(format="real-seir-v5-map-v1", name=name, configuration_sha256=config_sha,
                 data_sha256=cfg.data_sha256, layout=dict(model.slices), smoke=smoke)
    theta = torch.nn.Parameter(model.init())
    adam = torch.optim.Adam([theta], lr=schedule[0][1])
    lbfgs = torch.optim.LBFGS([theta], lr=1.0, max_iter=1, max_eval=20, history_size=cfg.lbfgs_history,
                              tolerance_grad=cfg.tolerance_grad, tolerance_change=cfg.tolerance_change,
                              line_search_fn="strong_wolfe")

    history, a_step, b_step, elapsed = [], 0, 0, 0.0
    best, best_loss, best_step = theta.detach().clone(), float("inf"), 0
    termination = None
    if checkpoint.exists():
        saved = read_checkpoint(checkpoint, model, "progress")
        if saved["smoke"] != smoke or saved["budget"] != budget:
            raise ValueError("Checkpoint budget or mode differs")
        with torch.no_grad():
            theta.copy_(saved["theta"])
        adam.load_state_dict(saved["adam"])
        lbfgs.load_state_dict(saved["lbfgs"])
        a_step, b_step, elapsed = saved["adam_steps"], saved["lbfgs_steps"], saved["elapsed_seconds"]
        best, best_loss, best_step = saved["best_theta"], saved["best_loss"], saved["best_step"]
        history = saved["history"]
        termination = saved["termination"]
    if done.exists():
        read_checkpoint(out / "final_map.pt", model, "final")
        return
    started = time.monotonic()

    def duration():
        return elapsed + time.monotonic() - started

    def record(stage, status):
        nonlocal best, best_loss, best_step
        k = a_step + b_step
        if status["loss"] < best_loss:
            best, best_loss, best_step = theta.detach().clone(), status["loss"], k
        history.append(dict(step=k, stage=stage, **status))

    def save_progress():
        save_pt(checkpoint, dict(**ident, kind="progress", theta=theta.detach().clone(),
                                 best_theta=best, best_loss=best_loss, best_step=best_step, history=history,
                                 elapsed_seconds=duration(), adam_steps=a_step, lbfgs_steps=b_step,
                                 adam=adam.state_dict(), lbfgs=lbfgs.state_dict(), budget=budget,
                                 termination=termination))
        if history:
            write_csv(out / "loss_history.csv", [list(history[0])] + [list(row.values()) for row in history])
            print(f"{name} {history[-1]['stage']} {a_step+b_step} {history[-1]['loss']:.10g}", flush=True)

    current, grad = assess(model, theta)
    if not history:
        record("initial", current)
        save_progress()

    while a_step < adam_limit:
        lr = schedule[0][1] if a_step < schedule[0][0] else schedule[1][1]
        adam.param_groups[0]["lr"] = lr
        theta.grad = grad
        adam.step()
        a_step += 1
        current, grad = assess(model, theta)
        record("adam", current)
        if a_step % cfg.checkpoint_every == 0 or a_step == adam_limit:
            save_progress()
        if pause_after == a_step:
            save_progress()
            return

    while termination is None and b_step < lb_limit:
        if current["grad_inf"] <= cfg.tolerance_grad:
            termination = "converged_gradient"
            break
        before = theta.detach().clone()
        loss_before = current["loss"]

        def closure():
            status, gradient = assess(model, theta)
            theta.grad = gradient
            return theta.new_tensor(status["loss"])

        lbfgs.step(closure)
        b_step += 1
        current, grad = assess(model, theta)
        record("lbfgs", current)
        if current["grad_inf"] <= cfg.tolerance_grad:
            termination = "converged_gradient"
        elif float((theta.detach() - before).abs().max()) <= cfg.tolerance_change and abs(current["loss"] - loss_before) <= cfg.tolerance_change:
            termination = "stalled_above_gradient_tolerance"
        if b_step % cfg.checkpoint_every == 0:
            save_progress()
        if pause_after == a_step + b_step:
            save_progress()
            return

    if termination is None:
        termination = "max_iterations"
    save_progress()
    timing = dict(adam_steps=a_step, lbfgs_steps=b_step, best_step=best_step, elapsed_seconds=duration(),
                  termination=termination, converged=termination == "converged_gradient",
                  final_grad_inf=current["grad_inf"], final_grad_l2=current["grad_l2"],
                  lbfgs_function_evaluations=lbfgs.state.get(theta, {}).get("func_evals", 0),
                  lbfgs_internal_iterations=lbfgs.state.get(theta, {}).get("n_iter", 0))
    save_pt(out / "final_map.pt", dict(**ident, kind="final", theta=theta.detach().clone(), optimization=timing,
                                       adam=adam.state_dict(), lbfgs=lbfgs.state_dict()))
    condition = ConditionalMAP(model, best)
    offset, _, _ = model.net_u.layout[-1]
    features = {key: model.hidden_features(best, t).detach() for key, t in
                (("observations", model.t_obs_all), ("collocation", model.t_col))}
    save_pt(out / "best_map.pt", dict(**ident, kind="best", theta=best, hidden_features=features,
                                      hidden_parameters=best[condition.fixed], output_parameters=model.unpack(best)["u"][offset:],
                                      free_indices=condition.free, fixed_indices=condition.fixed,
                                      free_reference=condition.reference, t_observations=model.t_obs_all,
                                      t_collocation=model.t_col, best_loss=best_loss, optimization=timing))
    export_diagnostics(model, best, out, timing, smoke)
    write_json(done, dict(**timing, name=name, smoke=smoke, configuration_sha256=config_sha))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name", choices=NAMES)
    parser.add_argument("--smoke-dir", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    base = args.smoke_dir.resolve() if args.smoke_dir else ROOT / "runs"
    if args.smoke_dir and base == ROOT / "runs":
        parser.error("Smoke output must use a separate directory")
    if args.smoke_dir:
        train(args.name, base / args.name, smoke=True)
    else:
        from .workflow import lock

        with lock(base / args.name / "worker.lock"):
            train(args.name, base / args.name)
