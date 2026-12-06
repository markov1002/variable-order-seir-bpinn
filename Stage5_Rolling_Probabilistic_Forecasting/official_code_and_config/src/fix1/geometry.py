"""Prior whitening, heteroskedastic Gaussian Fisher geometry and conditional MAP."""
import math
import time

import numpy as np
import torch

from .common import atomic, digest, write_csv, write_json
from .conditioning import PROTOCOL, verify_equivalence
from .diagnostics import metrics
from .train import save_pt
from .v5_reference import GNCoordinates


def arrays(path, **values):
    def write(temp):
        with temp.open("wb") as stream:
            np.savez_compressed(stream, **values)
    atomic(path, write)


def fisher(last, center, prior, validate=True):
    mean, precision, b = prior
    eye = torch.eye(len(center))
    zeros = torch.zeros_like(center)
    torch.testing.assert_close(b.T @ precision @ b, eye, atol=2e-12, rtol=2e-12)
    s0 = last.observation(last.parts(center), last.obs)[1].detach()

    def observation(x):
        mu, sd = last.observation(last.parts(center + b @ x), last.obs)
        return torch.cat(((mu / s0).ravel(), (math.sqrt(2) * sd / s0).ravel()))

    def physical(x, rows=None):
        values = last.physical(last.parts(center + b @ x), rows)[2]
        return (values * (last.phys_weight if rows is None else last.phys_weight[rows])).ravel()

    pieces = [torch.func.jacrev(observation, chunk_size=32)(zeros)]
    for start in range(0, len(last.model.tau), 32):
        rows = slice(start, start + 32)
        pieces.append(torch.func.jacrev(lambda x: physical(x, rows), chunk_size=16)(zeros))
    jac = torch.cat(pieces)
    gram = jac.T @ jac
    h = eye + 0.5 * (gram + gram.T)
    factor = torch.linalg.cholesky(h)
    factorization = "cholesky"
    if validate:
        augmented = torch.cat((jac, eye))
        white_j = torch.linalg.solve_triangular(factor, augmented.T, upper=False).T
        white = white_j.T @ white_j
        if (white - eye).abs().max() > 2e-8:
            # QR of [J; I] produces the same positive-diagonal triangular
            # precision factor without squaring the condition during assembly.
            _, upper = torch.linalg.qr(augmented, mode="reduced")
            factor = (upper.diag().sign()[:, None] * upper).T.contiguous()
            white_j = torch.linalg.solve_triangular(factor, augmented.T, upper=False).T
            white = white_j.T @ white_j
            factorization = "augmented_qr"
    coords = GNCoordinates(b, factor, center)
    if not validate:
        return coords, {}

    generator = torch.Generator().manual_seed(4109)
    direction = torch.randn(len(center), generator=generator)
    direction = direction / direction.norm()
    eps = 1e-4

    def vector(x):
        return torch.cat((observation(x), physical(x)))

    fd = (8 * (vector(eps * direction) - vector(-eps * direction)) -
          (vector(2 * eps * direction) - vector(-2 * eps * direction))) / (12 * eps)
    analytic = jac @ direction
    relative = float((analytic - fd).norm() / analytic.norm().clamp_min(1))
    if relative > 1e-6:
        # Find a stable stencil scale when endpoint roundoff is amplified.
        for step in (2e-4, 4e-4, 8e-4, 1.6e-3, 5e-5):
            candidate = (8 * (vector(step * direction) - vector(-step * direction)) -
                         (vector(2 * step * direction) - vector(-2 * step * direction))) / (12 * step)
            error = float((analytic - candidate).norm() / analytic.norm().clamp_min(1))
            if error < relative:
                eps, fd, relative = step, candidate, error
            if relative <= 1e-6:
                break
    if relative > 1e-6:
        raise ValueError(f"Fisher directional finite-difference error: {relative}")
    reverse_point = zeros.clone().requires_grad_()
    probe = torch.randn(len(fd), generator=generator)
    reverse, = torch.autograd.grad(vector(reverse_point).dot(probe), reverse_point)
    torch.testing.assert_close(reverse, jac.T @ probe, atol=2e-6, rtol=2e-9)
    eigenvalues = torch.linalg.eigvalsh(h)
    reconstruct = float((factor @ factor.T - h).norm() / h.norm())
    if eigenvalues[0] <= 0 or reconstruct > 1e-12:
        raise ValueError("Fisher matrix is not positive definite to numerical tolerance")
    z = (0.05 * torch.randn(len(center), generator=generator)).requires_grad_()
    selected = coords.to_centered(z)
    x = torch.linalg.solve_triangular(factor.T, z[:, None], upper=True).ravel()
    forward = center + b @ x
    torch.testing.assert_close(selected, forward, atol=2e-12, rtol=2e-12)
    torch.testing.assert_close(coords.to_sampler(selected), z, atol=2e-9, rtol=2e-9)
    u, expected = last.potential(selected), last.potential(forward)
    torch.testing.assert_close(u, expected, atol=2e-8, rtol=2e-12)
    gf, = torch.autograd.grad(u, selected, retain_graph=True)
    gz, = torch.autograd.grad(u, z)
    torch.testing.assert_close(gz, coords.A.T @ gf, atol=2e-9, rtol=2e-9)

    # Check the independent Gaussian prior calculation against the actual objective.
    p = last.terms(selected)
    penalty = sum(value for key, value in p.items() if key.endswith("_prior")) - last.hidden_prior - last.gate_prior
    torch.testing.assert_close(penalty, 0.5 * (selected - mean) @ precision @ (selected - mean),
                               atol=2e-10, rtol=2e-10)
    torch.testing.assert_close(white, eye, atol=2e-8, rtol=2e-8)
    n = s0.numel()
    report = dict(jacobian_shape=list(jac.shape), mean_rows=n, scale_rows=n, physics_rows=len(jac)-2*n,
                  noise_scale_eta_columns_l2=torch.linalg.vector_norm(jac[n:2*n, -2:], dim=0).tolist(),
                  max_asymmetry=float((h - h.T).abs().max()), positive_definite=True,
                  min_eigenvalue=float(eigenvalues[0]), max_eigenvalue=float(eigenvalues[-1]),
                  condition_number=float(eigenvalues[-1] / eigenvalues[0]), damping=0, factorization=factorization,
                  cholesky_relative_error=reconstruct,
                  prior_whitening_max_abs=float((b.T @ precision @ b - eye).abs().max()),
                  fisher_whitening_max_abs=float((white - eye).abs().max()),
                  fd_relative_l2=relative, fd_step=eps, fd_max_abs=float((analytic-fd).abs().max()),
                  reverse_max_abs=float((reverse-jac.T @ probe).abs().max()),
                  sample_roundtrip_max_abs=float((coords.to_sampler(selected)-z).detach().abs().max()),
                  affine_max_abs=float((selected-forward).detach().abs().max()),
                  potential_abs=float((u-expected).detach().abs()), gradient_max_abs=float((gz-coords.A.T @ gf).abs().max()),
                  prior_penalty_abs=float((penalty-0.5*(selected-mean) @ precision @ (selected-mean)).detach().abs()),
                  constant_log_abs_det=coords.log_abs_det)
    if min(report["noise_scale_eta_columns_l2"]) <= 0:
        raise ValueError("Noise scale is absent from the Fisher metric")
    return coords, (report, jac, h, s0)


def objective(last, free):
    terms = last.terms(free)
    total = sum(terms.values())
    gradient, = torch.autograd.grad(total, free)
    if not torch.isfinite(total) or not torch.isfinite(gradient).all():
        raise FloatingPointError("Non-finite conditional MAP objective or gradient")
    return float(total.detach()), gradient, {key: float(value.detach()) for key, value in terms.items()}


def summarize_point(last, free, b, coords):
    total, grad, terms = objective(last, free.detach().requires_grad_())
    with torch.no_grad():
        p = last.parts(free)
        a, beta, _ = last.predict(free)
        m = last.model
        fit = last.observation(p, last.obs)[0].numpy()
        eta = m.eta({"eta": p["eta"]}).tolist()
        return dict(total=total, **terms, prior_total=sum(v for k, v in terms.items() if k.endswith("_prior")),
                    grad_l2=float(grad.norm()), grad_inf=float(grad.abs().max()),
                    grad_prior_white_l2=float((b.T @ grad).norm()),
                    grad_fisher_white_l2=float((coords.A.T @ grad).norm()),
                    alpha_mean=float(a.mean()), alpha_min=float(a.min()), alpha_max=float(a.max()),
                    beta_mean=float(beta.mean()), beta_min=float(beta.min()), beta_max=float(beta.max()),
                    E0_people=float(last.initial(p)[1] * m.cfg.N), eta_I=eta[0], eta_R=eta[1],
                    I=metrics(m.y_obs[:, 0].numpy(), fit[:, 0], m.cfg.N),
                    R=metrics(m.y_obs[:, 1].numpy(), fit[:, 1], m.cfg.N))


def prepare(last, out, plan, smoke, smoke_steps=2):
    out.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    write_json(out/"equivalence.json", verify_equivalence(last))
    prior = last.prior()
    initial_coords, _ = fisher(last, last.reference, prior, validate=False)
    z = torch.nn.Parameter(torch.zeros_like(last.reference))
    optimizer = torch.optim.LBFGS([z], lr=1, max_iter=1, max_eval=20, history_size=100,
                                 tolerance_grad=plan["tolerance_grad"], tolerance_change=plan["tolerance_change"],
                                 line_search_fn="strong_wolfe")
    history = []
    terminated = "budget"
    candidate = smoke_steps if smoke else plan["candidate"]
    budget = smoke_steps if smoke else plan["maximum"]

    def closure():
        free = initial_coords.to_centered(z)
        loss, gradient, _ = objective(last, free)
        z.grad = initial_coords.A.T @ gradient
        return z.new_tensor(loss)

    def record(step):
        value, raw, terms = objective(last, initial_coords.to_centered(z))
        white = initial_coords.A.T @ raw
        history.append(dict(step=step, objective=value, observation=terms["observation"], physics=terms["physics"],
                            prior=sum(v for k, v in terms.items() if k.endswith("_prior")), grad_raw_l2=float(raw.norm()),
                            grad_fisher_initial_l2=float(white.norm()), grad_fisher_initial_inf=float(white.abs().max())))
        return value

    def persist_history():
        write_csv(out/"conditional_polish_history.csv", [list(history[0])] + [list(row.values()) for row in history])

    loss = record(0)
    best = z.detach().clone()
    best_loss = loss
    for step in range(1, budget + 1):
        before = z.detach().clone()
        previous = loss
        optimizer.step(closure)
        loss = record(step)
        if loss < best_loss:
            best, best_loss = z.detach().clone(), loss
        if step % 50 == 0:
            persist_history()
        if history[-1]["grad_fisher_initial_inf"] <= plan["tolerance_grad"]:
            terminated = "gradient_tolerance"
            break
        if step >= candidate and history[-1]["grad_fisher_initial_l2"] <= plan["quality_grad_l2"]:
            terminated = "candidate_budget_quality_target"
            break
        if (float((z.detach() - before).abs().max()) <= plan["tolerance_change"]
                and abs(loss - previous) <= plan["tolerance_change"]):
            terminated = "stalled_at_change_tolerance"
            break
    persist_history()
    mode = initial_coords.to_centered(best).detach()
    coords, (report, jac, h, sd) = fisher(last, mode, prior)
    source = last.source_sha
    identity = dict(checkpoint_sha256=source, config_sha256=last.model.config_sha, smoke=smoke,
                    conditioning_protocol=PROTOCOL, gate_index=last.gate_index, gate_raw=float(last.gate_raw),
                    gate_exponent=float(last.gate_exponent))
    write_json(out/"parameter_layout.json", dict(full_dim=last.model.D, fixed_dim=len(last.fixed), free_dim=len(last.free),
               fixed_indices=last.fixed.tolist(), free_indices=last.free.tolist(), blocks={
                   key: dict(start=lo, stop=hi, shape=[hi-lo]) for key, (lo, hi) in last.blocks.items()},
               output_weight_shape=[last.width_in, last.width_out], output_bias_shape=[last.width_out], **identity))
    save_pt(out/"original_map_reference.pt", dict(full=last.map_full, free=last.reference, **identity))
    save_pt(out/"conditional_map_polished.pt", dict(full=last.full(mode), free=mode, **identity))
    arrays(out/"fisher.npz", Q=prior[1].numpy(), B=coords.B.numpy(), L=coords.L.numpy(), H0=h.numpy(), J=jac.numpy(),
           A=coords.A.numpy(), s0=sd.numpy(), prior_mean=prior[0].numpy(), reference=mode.numpy(),
           hidden=last.map_full[last.hidden_indices].numpy(), fixed_values=last.map_full[last.fixed].numpy(),
           gate_raw=last.gate_raw.numpy(), gate_exponent=last.gate_exponent.numpy(),
           conditioning_protocol=np.array(PROTOCOL), free_indices=last.free.numpy(), fixed_indices=last.fixed.numpy(),
           analysis_time=last.eval_t.numpy(), physics_time=last.model.t_col.numpy())
    write_json(out/"fisher_validation.json", report)
    baseline, fitted = [summarize_point(last, point, prior[2], coords) for point in (last.reference, mode)]
    with torch.no_grad():
        orig_pred, new_pred = [last.predict(point) for point in (last.reference, mode)]
        change = {f"{name}_trajectory_rmse": float((old-new).square().mean().sqrt())
                  for name, old, new in zip(("alpha", "beta"), orig_pred, new_pred)}
    quality = fitted["grad_fisher_white_l2"] <= plan["quality_grad_l2"]
    note = ("The Fisher-whitened gradient is within the initialization quality target."
            if quality else
            "The initialization is nonstationary at the requested scale. Inspect initial chain gradients, "
            "warmup step sizes, divergences, energy and mixing before interpreting the posterior.")
    write_json(out/"conditional_polish_metrics.json", dict(original=baseline, polished=fitted, **change,
               steps=len(history)-1, termination=terminated, elapsed_seconds=time.perf_counter()-started,
               quality_target_met=quality, initialization_note=note, **identity))
    if not quality:
        print(f"{last.model.cfg.name}: {note}", flush=True)
    write_json(out/"prepared.json", dict(**identity, geometry_sha256=digest(out/"fisher.npz"), polish_plan=plan))
