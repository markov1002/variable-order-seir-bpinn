"""V4 spline SEIR-BPINN pilot with chain-local fixed affine GN metrics."""
import argparse
import json
import math
import os
import time
import hashlib
import tempfile
import csv
import uuid
from pathlib import Path
from contextlib import contextmanager
from collections import OrderedDict

import numpy as np
import torch
import torch.nn.functional as F

torch.set_default_dtype(torch.float64)

COMP = "SEIR"
SEGS = ((0, 10), (10, 20), (20, 50), (50, 90), (90, 120))

DATA_KEYS = ["data_seed", "N", "E0", "I0", "T", "sigma", "gamma", "alpha_profile", "noise_frac",
             "noise_floor", "gen_h", "gen_tg", "gen_ng", "gen_r", "gen_corr"]
MODEL_KEYS = DATA_KEYS + ["obs", "ic_source", "e0_mode", "e0_init_ratio", "e0_prior_sd", "col_h", "col_tg",
                          "col_ng", "col_r", "width_u", "depth_u", "n_alpha_basis", "n_beta_basis",
                          "tau_alpha", "tau_beta", "alpha_lo", "alpha_hi", "alpha_init", "beta_init", "p_lo",
                          "p_hi", "sigma_f", "w_phys", "phys_floor", "w_reg", "spline_ridge_sd", "p_prior_sd"]
VERSION = "bpinn-v4.0"
LEGACY_MAP_VERSION = "bpinn-v2.1"
CHAIN_KEYS = ("warmup", "samples", "max_tree_depth", "target_accept", "nuts_seed", "seeds", "save_every")


def signature(cfg):
    return json.dumps(dict(schema_version=VERSION, model=cfg.model_config,
                           data_sha256=cfg.data_sha256, input_sha256=cfg.input_sha256,
                           preconditioner_sha256=cfg.preconditioner_sha256,
                           **{k: getattr(cfg,k) for k in CHAIN_KEYS}), sort_keys=True)


def file_sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def data_sha(data):
    h = hashlib.sha256()
    for k in sorted(data):
        x = np.ascontiguousarray(data[k])
        h.update(k.encode()); h.update(str(x.dtype).encode()); h.update(str(x.shape).encode()); h.update(x.tobytes())
    return h.hexdigest()


def clean_json(x):
    if isinstance(x, dict): return {k: clean_json(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)): return [clean_json(v) for v in x]
    if isinstance(x, np.ndarray): return clean_json(x.tolist())
    if isinstance(x, np.generic): return clean_json(x.item())
    if isinstance(x, float) and not math.isfinite(x): return None
    return x


def replace_atomically(tmp, path):
    """Windows 下短暂的共享或访问锁解除后再提交同一文件。"""
    for attempt in range(6):
        try:
            os.replace(tmp, path)
            return
        except PermissionError as exc:
            if getattr(exc, "winerror", None) not in (5, 32, 33) or attempt == 5:
                raise
            time.sleep(0.05 * 2 ** attempt)


def atomic_json(path, obj):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(clean_json(obj), f, ensure_ascii=False, indent=2, allow_nan=False)
        replace_atomically(tmp, path)
    finally:
        if os.path.exists(tmp): os.unlink(tmp)


def atomic_npz(path, **arrays):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, suffix=".tmp")
    try:
        with os.fdopen(fd, "wb") as f: np.savez(f, **arrays)
        replace_atomically(tmp, path)
    finally:
        if os.path.exists(tmp): os.unlink(tmp)


@contextmanager
def exclusive_lock(path):
    # 遗留锁不自动清除：确认原进程已停止后再手动移除。
    try:
        fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        raise RuntimeError(f"锁已存在: {path}；请先确认原进程是否仍在运行")
    try:
        with os.fdopen(fd, "w") as f: f.write(str(os.getpid()))
        yield
    finally:
        os.unlink(path)



# =============================================================================
# 1. 真值与合成数据（与 PINN 版本相同）
# =============================================================================
def beta_true_fn(t):
    t = np.asarray(t, dtype=float)
    return 0.12 + 0.38 / (1.0 + np.exp((t - 35.0) / 4.0)) + 0.05 / (1.0 + np.exp(-(t - 80.0) / 6.0))


def alpha_true_fn(t, profile):
    t = np.asarray(t, dtype=float)
    if profile == "const":
        return np.full_like(t, 0.85)
    if profile == "tanh":
        return 0.80 - 0.12 * np.tanh((t - 60.0) / 20.0)
    if profile == "bump":
        return 0.88 - 0.12 * np.exp(-((t - 50.0) / 15.0) ** 2)
    raise ValueError(f"unknown alpha profile {profile}")


def make_mesh(T, h, t_g, n_g, r):
    """[0, t_g] 上分级网格 t_j = t_g (j/n_g)^r，(t_g, T] 上步长 h 的均匀网格。"""
    n_u = (T - t_g) / h
    if round(n_u) < 1 or abs(n_u - round(n_u)) > 1e-9:
        raise ValueError(f"(T - t_g)/h = {n_u} 必须是正整数")
    if t_g > 0:
        if n_g < 1:
            raise ValueError("t_g > 0 时 n_g 必须 >= 1")
        graded = t_g * (np.arange(n_g + 1) / n_g) ** r
    else:
        graded = np.zeros(1)
    uniform = t_g + h * np.arange(1, int(round(n_u)) + 1)
    return np.concatenate([graded, uniform])


def bspline_basis(x, n_basis, lo, hi, degree=3):
    """夹持均匀节点 B 样条基（Cox-de Boor），返回 [len(x), n_basis]，每行和为 1。"""
    n_int = n_basis - degree - 1
    if n_int < 0:
        raise ValueError(f"n_basis 至少为 {degree + 1}")
    interior = np.linspace(lo, hi, n_int + 2)[1:-1]
    kn = np.concatenate([np.full(degree + 1, lo), interior, np.full(degree + 1, hi)])
    x = np.clip(np.asarray(x, dtype=float), lo, hi)
    B = np.zeros((len(x), len(kn) - 1))
    for i in range(len(kn) - 1):
        if kn[i + 1] > kn[i]:
            B[:, i] = (x >= kn[i]) & (x < kn[i + 1])
    last = np.nonzero(kn[1:] > kn[:-1])[0].max()
    B[x >= hi] = 0.0
    B[x >= hi, last] = 1.0
    for d in range(1, degree + 1):
        Bn = np.zeros((len(x), len(kn) - 1 - d))
        for i in range(len(kn) - 1 - d):
            d1, d2 = kn[i + d] - kn[i], kn[i + d + 1] - kn[i + 1]
            if d1 > 0:
                Bn[:, i] += (x - kn[i]) / d1 * B[:, i]
            if d2 > 0:
                Bn[:, i] += (kn[i + d + 1] - x) / d2 * B[:, i + 1]
        B = Bn
    return B


def second_diff(K):
    D = np.zeros((K - 2, K))
    for i in range(K - 2):
        D[i, i:i + 3] = (1.0, -2.0, 1.0)
    return D


def logit(p):
    p = min(max(p, 1e-12), 1 - 1e-12)
    return math.log(p / (1.0 - p))


class MLP:
    def __init__(self, sizes):
        self.layout = []
        n = 0
        for a, b in zip(sizes[:-1], sizes[1:]):
            self.layout.append((n, a, b))
            n += a * b + b
        self.n_params = n
        std = torch.empty(n)
        for off, a, b in self.layout:
            std[off:off + a * b] = 1.0 / math.sqrt(a)
            std[off + a * b:off + a * b + b] = 1.0
        self.std = std

    def init(self, gen):
        return torch.randn(self.n_params, generator=gen) * self.std

    def __call__(self, th, x):
        """th [P], x [n,1] -> [n,out]"""
        h = x
        for i, (off, a, b) in enumerate(self.layout):
            h = h @ th[off:off + a * b].view(a, b) + th[off + a * b:off + a * b + b]
            if i < len(self.layout) - 1:
                h = torch.tanh(h)
        return h

    def batched(self, th, x):
        """th [M,P], x [n,1] -> [M,n,out]"""
        M = th.shape[0]
        h = x.unsqueeze(0).expand(M, -1, -1)
        for i, (off, a, b) in enumerate(self.layout):
            W = th[:, off:off + a * b].reshape(M, a, b)
            h = torch.bmm(h, W) + th[:, off + a * b:off + a * b + b].unsqueeze(1)
            if i < len(self.layout) - 1:
                h = torch.tanh(h)
        return h


# =============================================================================
# 4. BPINN 后验
# =============================================================================
class SplineFracSEIRBPINN:
    """
    参数（平铺成一个向量 theta，顺序见 self.slices）：
      u  状态网络权重；p  起步幂指数的原始参数；a  alpha 样条系数；b  beta 样条系数；
      e0 E0 的 logit 原始参数（仅 --e0_mode learn）
    neg_log_post(P) = 负对数后验（相差一个常数），与 PINN 实验 C 的总损失只差三个弱先验项。
    """

    def __init__(self, data, cfg):
        self.cfg = cfg
        self.T = float(cfg.T)
        self.sigma, self.gamma = cfg.sigma, cfg.gamma
        self.net_u = MLP([1] + [cfg.width_u] * cfg.depth_u + [4])
        self.obs_idx = [COMP.index(c) for c in cfg.obs]
        self.learn_e0 = cfg.e0_mode == "learn"

        y_all, days = data["y_obs"], data["t_obs"]
        iI, iR = COMP.index("I"), COMP.index("R")
        if cfg.ic_source == "true":
            self.I0, self.R0 = float(data["u0"][iI]), float(data["u0"][iR])
        else:
            self.I0, self.R0 = float(y_all[0, iI]), float(y_all[0, iR])
        e0_known = float(data["u0"][1])
        self.u0_fixed = torch.tensor([1.0 - e0_known - self.I0 - self.R0, e0_known, self.I0, self.R0])
        self.e0_room = 1.0 - self.I0 - self.R0           # E0 + S0 的总量
        if min(self.I0, self.R0, e0_known) < 0 or self.e0_room <= 0 or e0_known > self.e0_room:
            raise ValueError("初始状态不合法")
        self.e0_raw0 = logit(cfg.e0_init_ratio * self.I0 / self.e0_room)

        m = days > 0
        self.t_obs_all = torch.tensor(days)
        self.t_obs = torch.tensor(days[m])
        self.y_obs = torch.tensor(y_all[m][:, self.obs_idx])
        self.sd_obs = torch.tensor(data["sd_obs"][m][:, self.obs_idx])

        t_col = make_mesh(cfg.T, cfg.col_h, cfg.col_tg, cfg.col_ng, cfg.col_r)
        self.t_col = torch.tensor(t_col)
        self.tau = self.t_col[1:] - self.t_col[:-1]
        self._prep_l1()

        # 物理残差分母：只由数据构造，不含参数（与 PINN 相同）
        def interp(k):
            return np.clip(np.interp(t_col[1:], days, y_all[:, k]), 0.0, None)

        ref_I, ref_R = interp(iI), interp(iR)
        ref_E = interp(1) if "E" in cfg.obs else (cfg.gamma / cfg.sigma) * ref_I
        refs = np.stack([ref_E + ref_I + ref_R, ref_E, ref_I, ref_R], 1)
        self.denom = torch.tensor(refs + cfg.phys_floor * refs.max(0))
        if not torch.isfinite(self.denom).all() or not (self.denom > 0).all():
            raise ValueError("物理残差归一化分母必须严格为正")
        m_ref = refs.mean(0)
        guess = np.clip(np.array([1.0 - m_ref[1] - m_ref[2] - m_ref[3], m_ref[1], m_ref[2], m_ref[3]]), 1e-6, None)
        self.c_u = torch.log(torch.tensor(guess / guess.sum()))

        # 样条基与先验精度矩阵
        self.Ka, self.Kb = cfg.n_alpha_basis, cfg.n_beta_basis
        t1 = t_col[1:]
        self.Ba_col = torch.tensor(bspline_basis(t1, self.Ka, 0.0, self.T))
        self.Bb_col = torch.tensor(bspline_basis(t1, self.Kb, 0.0, self.T))
        self.t_eval = np.linspace(0.0, self.T, 241)
        self.Ba_eval = torch.tensor(bspline_basis(self.t_eval, self.Ka, 0.0, self.T))
        self.Bb_eval = torch.tensor(bspline_basis(self.t_eval, self.Kb, 0.0, self.T))
        self.ca0 = logit((cfg.alpha_init - cfg.alpha_lo) / (cfg.alpha_hi - cfg.alpha_lo))
        self.cb0 = math.log(math.expm1(cfg.beta_init))

        def precision(K, tau):
            D2 = torch.tensor(second_diff(K))
            return D2.T @ D2 / tau ** 2 + torch.eye(K) / cfg.spline_ridge_sd ** 2

        self.Qa = precision(self.Ka, cfg.tau_alpha)
        self.Qb = precision(self.Kb, cfg.tau_beta)
        self.p_raw0 = logit((cfg.alpha_init - cfg.p_lo) / (cfg.p_hi - cfg.p_lo))

        sizes = [("u", self.net_u.n_params), ("p", 1), ("a", self.Ka), ("b", self.Kb)]
        if self.learn_e0:
            sizes.append(("e0", 1))
        self.slices = OrderedDict()
        off = 0
        for k, n in sizes:
            self.slices[k] = (off, off + n)
            off += n
        self.D = off

    # ---------------- 参数打包 ----------------
    def unpack(self, theta):
        return {k: theta[..., s:e] for k, (s, e) in self.slices.items()}

    def pack(self, P):
        return torch.cat([P[k].reshape(-1) for k in self.slices])

    def init_params(self, gen):
        P = {"u": self.net_u.init(gen), "p": torch.tensor([self.p_raw0]),
             "a": torch.full((self.Ka,), self.ca0), "b": torch.full((self.Kb,), self.cb0)}
        if self.learn_e0:
            P["e0"] = torch.tensor([self.e0_raw0])
        return P

    # ---------------- L1 算子 ----------------
    def _prep_l1(self):
        t = self.t_col
        N = t.numel() - 1
        i = torch.arange(N).unsqueeze(1)
        k = torch.arange(N).unsqueeze(0)
        self.l1_lower = (k <= i).double()
        self.l1_strict = (k < i).double()
        tn = t[1:].unsqueeze(1)
        self.log_left = torch.log((tn - t[:-1].unsqueeze(0)).clamp_min(1e-300))
        self.log_right = torch.log((tn - t[1:].unsqueeze(0)).clamp_min(1e-300))
        self.inv_tau = (1.0 / self.tau).unsqueeze(0)

    def caputo_l1(self, u, alpha):
        """u [N+1,4]，alpha [N] -> D^alpha u [N,4]；第 n 行只依赖 alpha_n。"""
        p = (1.0 - alpha).unsqueeze(1)
        Lp = torch.exp(p * self.log_left) * self.l1_lower
        Rp = torch.exp(p * self.log_right) * self.l1_strict
        c = torch.exp(-torch.lgamma(2.0 - alpha)).unsqueeze(1)
        return (c * (Lp - Rp) * self.inv_tau) @ (u[1:] - u[:-1])

    # ---------------- 输出（单组参数与批量参数通用的部分）----------------
    def to_x(self, t):
        return (2.0 * t / self.T - 1.0).unsqueeze(1)

    def p_exp(self, p_raw):
        return self.cfg.p_lo + (self.cfg.p_hi - self.cfg.p_lo) * torch.sigmoid(p_raw)

    def alpha_B(self, c, B):
        cfg = self.cfg
        a = cfg.alpha_lo + (cfg.alpha_hi - cfg.alpha_lo) * torch.sigmoid(c @ B.T)
        return a.clamp(min=cfg.alpha_lo, max=min(cfg.alpha_hi, 1.0 - 1e-12))

    def beta_B(self, c, B):
        return F.softplus(c @ B.T) + 1e-6

    def e0_value(self, P):
        if not self.learn_e0:
            return self.u0_fixed[1].expand(P["p"].shape[:-1])
        return self.e0_room * torch.sigmoid(P["e0"][..., 0])

    def u0(self, P):
        """单组参数 -> [4]；批量参数 -> [M,4]"""
        if not self.learn_e0:
            return self.u0_fixed if P["p"].dim() == 1 else self.u0_fixed.expand(P["p"].shape[0], 4)
        E0 = self.e0_value(P)
        I0 = torch.full_like(E0, self.I0)
        R0 = torch.full_like(E0, self.R0)
        return torch.stack([self.e0_room - E0, E0, I0, R0], -1)

    def state(self, P, t):
        """单组参数：u(t) = (1-w) u0 + w softmax(NN+c_u)，w=(t/T)^p -> [n,4]"""
        s = torch.softmax(self.net_u(P["u"], self.to_x(t)) + self.c_u, dim=-1)
        log_tt = torch.log((t / self.T).clamp_min(1e-300))
        w = (torch.exp(self.p_exp(P["p"][0]) * log_tt) * (t > 0)).unsqueeze(1)
        return (1.0 - w) * self.u0(P) + w * s

    def state_batch(self, P, t):
        """批量参数 [M,...] -> [M,n,4]"""
        s = torch.softmax(self.net_u.batched(P["u"], self.to_x(t)) + self.c_u, dim=-1)
        log_tt = torch.log((t / self.T).clamp_min(1e-300))
        w = (torch.exp(self.p_exp(P["p"][:, 0]).unsqueeze(1) * log_tt.unsqueeze(0)) * (t > 0)).unsqueeze(2)
        return (1.0 - w) * self.u0(P).unsqueeze(1) + w * s

    # ---------------- 似然与先验 ----------------
    def residual(self, u_col, alpha_n, beta_n):
        D = self.caputo_l1(u_col, alpha_n)
        u = u_col[1:]
        S, E, I = u[:, 0], u[:, 1], u[:, 2]
        inf = beta_n * S * I
        f = torch.stack([-inf, inf - self.sigma * E, self.sigma * E - self.gamma * I, self.gamma * I], 1)
        return (D - f) / self.denom

    def residual_terms(self, P):
        u_obs = self.state(P, self.t_obs)[:, self.obs_idx]
        u_col = self.state(P, self.t_col)
        r = self.residual(u_col, self.alpha_B(P["a"], self.Ba_col), self.beta_B(P["b"], self.Bb_col))
        return (self.y_obs - u_obs) / self.sd_obs, r

    def weighted_residual(self, theta):
        data, phys = self.residual_terms(self.unpack(theta))
        weight = (self.cfg.w_phys * self.tau).sqrt().unsqueeze(1) / self.cfg.sigma_f
        return torch.cat((data.ravel(), (weight * phys).ravel()))

    def losses(self, P):
        cfg = self.cfg
        data, r = self.residual_terms(P)
        L_data = 0.5 * data.square().sum()
        L_phys = 0.5 * (self.tau.unsqueeze(1) * (r / cfg.sigma_f) ** 2).sum(0)       # [4]
        L_reg = 0.5 * ((P["u"] / self.net_u.std) ** 2).sum()
        da, db = P["a"] - self.ca0, P["b"] - self.cb0
        L_pen_a = 0.5 * da @ (self.Qa @ da)
        L_pen_b = 0.5 * db @ (self.Qb @ db)
        L_p = 0.5 * ((P["p"][0] - self.p_raw0) / cfg.p_prior_sd) ** 2
        L_e0 = (0.5 * ((P["e0"][0] - self.e0_raw0) / cfg.e0_prior_sd) ** 2) if self.learn_e0 else torch.zeros(())
        return dict(data=L_data, phys=L_phys, reg=L_reg, pen_a=L_pen_a, pen_b=L_pen_b, pen_p=L_p, pen_e0=L_e0)

    def total(self, L, eqs=COMP):
        mask = torch.tensor([1.0 if c in eqs else 0.0 for c in COMP])
        return (L["data"] + self.cfg.w_phys * (L["phys"] * mask).sum() + self.cfg.w_reg * L["reg"]
                + L["pen_a"] + L["pen_b"] + L["pen_p"] + L["pen_e0"])

    def neg_log_post(self, P):
        return self.total(self.losses(P))


# =============================================================================
# 5. 数值检查
# =============================================================================
def prior_geometry(model):
    mean = torch.zeros(model.D, dtype=torch.float64)
    Q = torch.zeros((model.D, model.D), dtype=torch.float64)
    B = torch.zeros_like(Q)
    for key, (lo, hi) in model.slices.items():
        if key in ("a", "b"):
            center, precision = (model.ca0, model.Qa) if key == "a" else (model.cb0, model.Qb)
            scale = torch.linalg.solve_triangular(torch.linalg.cholesky(precision).T,
                                                  torch.eye(hi - lo), upper=True)
        else:
            if key == "u":
                center, sd = 0.0, model.net_u.std / math.sqrt(model.cfg.w_reg)
            elif key == "p":
                center, sd = model.p_raw0, torch.tensor([model.cfg.p_prior_sd])
            elif key == "e0":
                center, sd = model.e0_raw0, torch.tensor([model.cfg.e0_prior_sd])
            else:
                raise ValueError(f"Unexpected parameter block {key}")
            precision, scale = torch.diag(sd.reciprocal().square()), torch.diag(sd)
        mean[lo:hi] = center
        Q[lo:hi, lo:hi], B[lo:hi, lo:hi] = precision, scale
    return mean, Q, B


class GNCoordinates:
    """Fixed affine sampling coordinates for one chain's original posterior."""

    def __init__(self, B, L, reference):
        self.B, self.L, self.reference = B, L, reference
        self.A = torch.linalg.solve_triangular(L, B.T, upper=False).T.contiguous()
        self.log_abs_det = float(B.diag().log().sum() - L.diag().log().sum())

    def to_sampler(self, theta):
        x = self.prior_displacement(theta - self.reference)
        return x @ self.L

    def prior_displacement(self, delta):
        return torch.linalg.solve_triangular(self.B, delta.unsqueeze(-1), upper=True).squeeze(-1)

    def to_centered(self, z):
        return self.reference + z @ self.A.T


GEOMETRY = dict(method="local_GN_with_nonlinear_jacobian_penalty", factor="cholesky", network_sd_cap=0.08,
                neighborhood_white_rms=0.03, probe_seeds=[811, 947])


def preconditioner_signature(cfg, chain):
    return json.dumps(dict(schema_version=VERSION, model=cfg.model_config, data_sha256=cfg.data_sha256,
                           input_sha256=cfg.input_sha256, geometry=GEOMETRY, reference_seed=chain),
                      sort_keys=True)


def geometry_probes(model, reps, maps, jac, chain):
    """Compare actual changes to local quadratics, including the linear term."""
    rng = torch.Generator().manual_seed(217)
    probes = []
    rep, baseline = reps
    for seed, theta in maps.items():
        raw = theta.detach().requires_grad_(True)
        value = model.neg_log_post(model.unpack(raw))
        gradient, = torch.autograd.grad(value, raw)
        for index in range(4):
            noise = torch.randn(model.D, generator=rng)
            d = rep.A @ noise
            d_base = baseline.A @ noise
            dx_norm = float(rep.prior_displacement(d).norm())
            dx_base_norm = float(rep.prior_displacement(d_base).norm())
            for scale in (0.01, 0.05, 0.2):
                for kind, delta, coords in (
                    ("v4", scale * d, rep),
                    ("undamped_same_sampler_sd", scale * d_base, baseline),
                    ("undamped_matched_white_l2", scale * d_base * dx_norm / dx_base_norm, baseline),
                ):
                    dx = rep.prior_displacement(delta)
                    du = dx[:model.net_u.n_params]
                    hz = coords.to_sampler(coords.reference + delta)
                    linear = float(gradient @ delta)
                    actual = float(model.neg_log_post(model.unpack(theta + delta)) - value.detach())
                    row = dict(map_seed=seed, reference_seed=chain, direction=index, nominal_sd=scale,
                               metric=kind, raw_l2=float(delta.norm()), prior_white_l2=float(dx.norm()),
                               network_prior_white_rms=float(du.square().mean().sqrt()), linear=linear,
                               true_change=actual, true_minus_linear=actual - linear,
                               metric_quadratic=float(0.5 * hz.square().sum()))
                    if seed == chain:
                        row["gn_quadratic"] = float(0.5 * ((jac @ dx).square().sum() + dx.square().sum()))
                    probes.append(row)
    return probes


def build_preconditioner(model, cfg, maps, chain, log):
    path = cfg.inputs / f"preconditioner_chain{chain}.npz"
    with exclusive_lock(path.with_suffix(".lock")):
        if path.exists():
            raise FileExistsError(f"Preconditioner already exists: {path}")
        started = time.perf_counter()
        mu, Q, B = prior_geometry(model)
        eye = torch.eye(model.D)
        reference = maps[chain]
        d_net = model.net_u.n_params
        zero = torch.zeros(model.D)

        def residual_in_white(x):
            return model.weighted_residual(reference + B @ x)

        differentiate = torch.func.jacrev(residual_in_white, chunk_size=cfg.jacobian_chunk)
        log(f"chain {chain}: building MAP residual Jacobian")
        jac = differentiate(zero)
        gram = jac.T @ jac
        H0 = eye + 0.5 * (gram + gram.T)
        whitening = float((B.T @ Q @ B - eye).abs().max())
        direction = torch.randn(model.D, generator=torch.Generator().manual_seed(119))
        direction /= direction.norm()
        eps = 1e-4
        d = eps * direction
        fd = (8 * (residual_in_white(d) - residual_in_white(-d))
              - (residual_in_white(2*d) - residual_in_white(-2*d))) / (12 * eps)
        jvp = jac @ direction
        j_error = float((jvp - fd).norm() / jvp.norm().clamp_min(1.0))
        log(f"chain {chain}: prior whitening {whitening:.3g}, Jacobian directional check {j_error:.3g}")
        if j_error > 1e-6 or whitening > 1e-10:
            raise ValueError("Gauss–Newton Jacobian or prior whitening check failed")
        L0 = torch.linalg.cholesky(H0)
        baseline = GNCoordinates(B, L0, reference)
        H = H0.clone()
        H.diagonal()[:d_net].add_(GEOMETRY["network_sd_cap"] ** -2)
        probes_info = []
        for probe_seed in GEOMETRY["probe_seeds"]:
            rng = torch.Generator().manual_seed(probe_seed)
            random = torch.randn(model.D, generator=rng)
            x = torch.linalg.solve_triangular(L0.T, random[:, None], upper=True).squeeze(1)
            x *= GEOMETRY["neighborhood_white_rms"] / x[:d_net].square().mean().sqrt()
            log(f"chain {chain}: evaluating nearby Jacobian, direction {probe_seed}")
            delta_jac = differentiate(x) - jac
            H += (delta_jac.T @ delta_jac) / len(GEOMETRY["probe_seeds"])
            probes_info.append(dict(seed=probe_seed, prior_white_l2=float(x.norm()),
                                    raw_l2=float((B @ x).norm()), delta_jac_fro=float(delta_jac.norm())))
        if not torch.isfinite(H).all():
            raise FloatingPointError("Nonfinite Gauss–Newton matrix")
        H = 0.5 * (H + H.T)
        L = torch.linalg.cholesky(H)
        rep = GNCoordinates(B, L, reference)
        factor_error = float((L @ L.T - H).norm() / H.norm())
        white_map = torch.linalg.solve_triangular(L.T, eye, upper=True)
        inverse_error = float((L.T @ white_map - eye).abs().max())
        max_network_sd = float(white_map[:d_net].norm(dim=1).max())
        if max_network_sd > GEOMETRY["network_sd_cap"] * (1 + 1e-9):
            raise ValueError("Network prior-white scale cap was not applied")
        log(f"chain {chain}: relative factor residual {factor_error:.3g}, inverse check {inverse_error:.3g}")
        if factor_error > 1e-11 or inverse_error > 1e-9:
            raise ValueError("Gauss–Newton Cholesky numerical check failed")
        checks = geometry_probes(model, (rep, baseline), maps, jac, chain)
        other = rep.to_sampler(maps[1 - chain])
        atomic_npz(path, signature=preconditioner_signature(cfg, chain), reference=reference.numpy(),
                   L=L.numpy())
        def condition_bound(matrix, factor):
            return float(torch.linalg.matrix_norm(matrix, ord=float("inf"))
                         * torch.linalg.matrix_norm(torch.cholesky_inverse(factor), ord=float("inf")))

        report = dict(reference_seed=chain, shape=list(H.shape), residual_dimensions=jac.shape[0],
                      geometry=GEOMETRY, archive_sha256=file_sha(path), white_prior_max_abs_error=whitening,
                      whitened_jacobian_directional_rel_error=j_error, factor_relative_error=factor_error,
                      triangular_inverse_max_abs=inverse_error, log_abs_det=rep.log_abs_det,
                      actual_max_network_white_sd=max_network_sd,
                      hessian_condition_upper_bound=condition_bound(H, L),
                      undamped_condition_upper_bound=condition_bound(H0, L0), cross_map_sampler_l2=float(other.norm()),
                      nonlinear_probe_displacements=probes_info, directional_checks=checks,
                      build_seconds=time.perf_counter() - started)
        atomic_json(path.with_suffix(".json"), report)
        log(f"chain {chain}: condition upper bound {report['hessian_condition_upper_bound']:.4g}, "
            f"other MAP distance {other.norm():.4g}, {report['build_seconds']:.1f}s")
        return rep


def load_preconditioner(cfg, model, maps):
    _, _, B = prior_geometry(model)
    reps = {}
    cfg.preconditioner_sha256 = {}
    for chain, reference in maps.items():
        path = cfg.inputs / f"preconditioner_chain{chain}.npz"
        info = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
        digest = file_sha(path)
        if digest != info["archive_sha256"]:
            raise ValueError(f"Chain {chain} preconditioner digest mismatch")
        with np.load(path, allow_pickle=False) as archive:
            if str(archive["signature"]) != preconditioner_signature(cfg, chain):
                raise ValueError(f"Chain {chain} preconditioner signature mismatch")
            L, center = (torch.from_numpy(archive[k]) for k in ("L", "reference"))
        for matrix, shape in ((L, (model.D, model.D)), (center, (model.D,))):
            if matrix.dtype != torch.float64 or matrix.shape != shape or not torch.isfinite(matrix).all():
                raise ValueError(f"Chain {chain} invalid preconditioner matrix")
        if not torch.equal(reference, center) or not (L.diag() > 0).all():
            raise ValueError(f"Chain {chain} preconditioner center or precision invalid")
        if torch.count_nonzero(L.triu(1)):
            raise ValueError(f"Chain {chain} preconditioner factor is not lower triangular")
        cfg.preconditioner_sha256[str(chain)] = digest
        reps[chain] = GNCoordinates(B, L, center)
    return reps


def finite_potential(model, rep, theta_z, fail):
    z = theta_z.view_as(theta_z)
    if not torch.isfinite(z).all():
        fail("采样坐标")
    theta = rep.to_centered(z)
    if not torch.isfinite(theta).all():
        fail("还原的参数")
    energy = model.neg_log_post(model.unpack(theta))
    if not torch.isfinite(energy):
        fail("势能")

    def validate_gradient(gradient):
        if not torch.isfinite(gradient).all():
            fail("采样坐标势能梯度")

    if z.requires_grad:
        z.register_hook(validate_gradient)
    return energy


def validation(model, reps, maps, cfg, log):
    rng = torch.Generator().manual_seed(1197)
    mu, Q, B = prior_geometry(model)
    rows = []
    gradients = {}
    for chain, rep in reps.items():
        for seed, theta_map in maps.items():
            start = rep.to_sampler(theta_map)
            perturbation = 0.05 * torch.randn(model.D, generator=rng)
            for label, point, raw in (("map", start, theta_map),
                                      ("perturbed", start + perturbation, theta_map + rep.A @ perturbation)):
                z = point.detach().requires_grad_(True)
                theta = raw.detach().requires_grad_(True)
                sampled_theta = rep.to_centered(z)
                roundtrip = float((sampled_theta - theta).abs().max().detach())
                sample_energy = model.neg_log_post(model.unpack(sampled_theta))
                terms = model.losses(model.unpack(theta))
                likelihood = terms["data"] + cfg.w_phys * terms["phys"].sum()
                residual_energy = 0.5 * model.weighted_residual(theta).square().sum()
                torch.testing.assert_close(likelihood, residual_energy, atol=1e-12, rtol=1e-12)
                energy = model.total(terms)
                grad_raw, = torch.autograd.grad(energy, theta, retain_graph=True)
                grad_prior, = torch.autograd.grad(energy - likelihood, theta)
                grad_z, = torch.autograd.grad(sample_energy, z)
                prior = energy - likelihood
                centered = theta.detach() - mu
                prior_error = abs(float(prior.detach() - 0.5 * centered @ Q @ centered))
                prior_grad_error = float((grad_prior - Q @ centered).abs().max())
                chain_rule = float((grad_z - rep.A.T @ grad_raw).abs().max())
                energy_error = abs(float(energy.detach() - sample_energy.detach()))
                fd_error = 0.0
                with torch.no_grad():
                    for _ in range(3):
                        d = torch.randn(model.D, generator=rng)
                        d /= d.norm()
                        eps = 1e-4
                        f = lambda q: model.neg_log_post(model.unpack(rep.to_centered(q)))
                        derivative = (8 * (f(z + eps*d) - f(z - eps*d))
                                      - (f(z + 2*eps*d) - f(z - 2*eps*d))) / (12*eps)
                        exact = float(grad_z @ d)
                        fd_error = max(fd_error, abs(float(derivative) - exact) / max(1.0, abs(exact)))
                if (roundtrip > 1e-9 or energy_error > 1e-7 or fd_error > 2e-5 or
                        chain_rule > 1e-6 or prior_error > 1e-9 or prior_grad_error > 1e-10):
                    raise ValueError(f"Numerical check failed for metric {chain}, MAP {seed}, {label}: "
                                     f"{roundtrip=}, {energy_error=}, {fd_error=}, {chain_rule=}, "
                                     f"{prior_error=}, {prior_grad_error=}")
                rows.append(dict(chain=chain, map_seed=seed, point=label, roundtrip_max_abs=roundtrip,
                                 energy_abs_error=energy_error, directional_gradient_rel_error=fd_error,
                                 gradient_chain_rule_max_abs=chain_rule, prior_energy_abs_error=prior_error,
                                 prior_gradient_max_abs_error=prior_grad_error,
                                 original_gradient_l2=float(grad_raw.norm()), sampler_gradient_l2=float(grad_z.norm())))
        with np.load(cfg.inputs / f"map_seed{chain}.npz", allow_pickle=False) as f:
            before = rep.A.T @ torch.from_numpy(f["initial_gradient"])
            after = rep.A.T @ torch.from_numpy(f["gradient"])
        gradients.update({f"seed{chain}_initial": before.numpy(), f"seed{chain}_optimized": after.numpy()})

    measurements = []
    z = torch.zeros(model.D, requires_grad=True)
    rep = reps[0]
    for i in range(25):
        started = time.perf_counter()
        torch.autograd.grad(model.neg_log_post(model.unpack(rep.to_centered(z))), z)
        if i >= 5:
            measurements.append(time.perf_counter() - started)
    report = dict(checks=rows, gradient_median_ms=float(np.median(measurements))*1000,
                  benchmark_calls=len(measurements), threads=cfg.threads,
                  preconditioner_sha256=cfg.preconditioner_sha256,
                  per_map_sampler_gradients={k: dict(l2=float(np.linalg.norm(v)), linf=float(np.abs(v).max()))
                                             for k, v in gradients.items()})
    atomic_npz(Path(cfg.out) / "map_sampler_gradients.npz", **gradients)
    atomic_json(Path(cfg.out) / "local_validation.json", report)
    log(json.dumps(report))


def run_chain(model, cfg, rep, maps, chain, log):
    d = Path(cfg.out) / "chains"; d.mkdir(parents=True, exist_ok=True)
    with exclusive_lock(d / f"chain_{chain}.lock"):
        return _run_chain(model, cfg, rep, maps, chain, log)


def _run_chain(model, cfg, rep, maps, chain, log):
    import pyro
    from pyro.infer import MCMC, NUTS

    d = os.path.join(cfg.out, "chains")
    os.makedirs(d, exist_ok=True)
    path = os.path.join(d, f"chain_{chain}.npz")
    sig = signature(cfg)
    if os.path.exists(path):
        raise FileExistsError(f"Chain {chain} already exists: {path}")
    journal = Path(d) / f"chain_{chain}_attempt_{uuid.uuid4().hex[:12]}"
    journal.mkdir()
    status_path = journal / "status.json"
    chain_log = journal / "log.txt"
    parent_log = log
    def log(msg):
        parent_log(msg)
        with open(chain_log, "a", encoding="utf-8") as f: f.write(msg + "\n")
    atomic_json(status_path, dict(status="initializing", chain=chain, sig=sig, exact_resume=False))
    try:
        seed = chain
        theta_map = maps[seed]
        init = rep.to_sampler(theta_map)
        reconstructed = rep.to_centered(init)
        if not torch.isfinite(init).all() or not torch.isfinite(reconstructed).all():
            raise FloatingPointError(f"chain {chain}: 初始参数空间转换非有限")
        torch.testing.assert_close(reconstructed, theta_map, rtol=1e-9, atol=1e-9)
        z = init.detach().clone().requires_grad_(True)
        theta = rep.to_centered(z)
        if not torch.isfinite(z).all() or not torch.isfinite(theta).all():
            raise FloatingPointError(f"chain {chain}: 初始采样坐标或还原参数非有限")
        e = model.neg_log_post(model.unpack(theta))
        if not torch.isfinite(e):
            raise FloatingPointError(f"chain {chain}: 初始势能非有限")
        g, = torch.autograd.grad(e, z)
        if not torch.isfinite(g).all():
            raise FloatingPointError(f"chain {chain}: 初始势能梯度非有限")
        initial_check = dict(potential=float(e.detach()), gradient_l2=float(g.norm()),
                             gradient_linf=float(g.abs().max()), dimensions=model.D,
                             roundtrip_max_abs=float((theta_map - reconstructed).abs().max()))
        atomic_json(journal / "initial_check.json", initial_check)
        log(f"[chain {chain}] 初始势能 {initial_check['potential']:.6f}，"
            f"采样坐标梯度 L2 {initial_check['gradient_l2']:.3g}，"
            f"参数转换最大往返误差 {initial_check['roundtrip_max_abs']:.2e}")
    except BaseException as exc:
        atomic_json(status_path, dict(status="initialization_failed", chain=chain,
                                     error=repr(exc), saved_draws=0, exact_resume=False))
        raise

    n_iter = cfg.warmup + cfg.samples
    log(f"[chain {chain}] MAP seed {seed}, local GN metric SHA-256 "
        f"{cfg.preconditioner_sha256[str(chain)]}")

    calls = 0
    setup_calls = 0
    previous_calls = 0
    initial_step_size = None
    trace = dict(stage=[], step=[], potential_calls=[], acceptance_probability=[],
                 raw_l2_from_map=[], raw_l2_jump=[])
    warmup_final_mass = None
    previous_draw = theta_map

    def fail_invalid(quantity):
        raise FloatingPointError(
            f"chain {chain}: {quantity}非有限 (势能调用 {calls}，已完成迭代 {len(trace['stage'])})"
        )

    def potential(params):
        nonlocal calls
        calls += 1
        return finite_potential(model, rep, params["theta"], fail_invalid)

    class TracedNUTS(NUTS):
        def setup(self, warmup_steps, *args, **kwargs):
            nonlocal initial_step_size, setup_calls, previous_calls
            super().setup(warmup_steps, *args, **kwargs)
            initial_step_size = float(self.step_size)
            if not math.isfinite(initial_step_size) or initial_step_size <= 0:
                raise FloatingPointError(f"chain {chain}: Pyro 初始化步长非法 {initial_step_size}")
            setup_calls = previous_calls = calls
            log(f"[chain {chain}] Pyro 初始化步长 {initial_step_size:.6g}；设置阶段势能调用 {setup_calls}")

        def sample(self, params):
            # Pyro 1.9.1 updates its running mean with weight 1/n, where n
            # restarts after warmup. Recover the probability before rounding.
            before = self._mean_accept_prob
            draw = super().sample(params)
            n = self._t if self._t <= self._warmup_steps else self._t - self._warmup_steps
            prob = before + n * (self._mean_accept_prob - before)
            if not math.isfinite(prob) or not -1e-10 <= prob <= 1 + 1e-10:
                raise RuntimeError(f"Invalid Pyro acceptance statistic: {prob}")
            self.iteration_acceptance_probability = min(1.0, max(0.0, prob))
            return draw

    def current_mass(kernel):
        mass = kernel.mass_matrix_adapter.inverse_mass_matrix[("theta",)]
        if mass.shape != (model.D,) or not torch.isfinite(mass).all() or not (mass > 0).all():
            raise RuntimeError("Invalid diagonal inverse mass")
        return mass.detach().clone()

    pending = []
    saved = 0
    def flush_partial():
        nonlocal saved
        if pending:
            a = np.stack(pending)
            atomic_npz(journal / f"draws_{saved:06d}_{saved+len(a):06d}.npz", sig=sig, samples=a)
            saved += len(a); pending.clear()
        atomic_npz(journal / "trace.npz", stage=np.asarray(trace["stage"], dtype=int),
                   step=np.asarray(trace["step"]), potential_calls=np.asarray(trace["potential_calls"], dtype=int),
                   acceptance_probability=np.asarray(trace["acceptance_probability"]),
                   raw_l2_from_map=np.asarray(trace["raw_l2_from_map"]), raw_l2_jump=np.asarray(trace["raw_l2_jump"]),
                   total_potential_calls=calls, setup_potential_calls=setup_calls,
                   initial_step_size=np.nan if initial_step_size is None else initial_step_size)
        atomic_json(status_path, dict(status="sampling", chain=chain, sig=sig,
                                     iterations=len(trace["stage"]), saved_draws=saved,
                                     initial_step_size=initial_step_size, total_potential_calls=calls,
                                     exact_resume=False))
    t_start = time.time()

    def hook(kernel, params, stage, i):
        nonlocal previous_calls, previous_draw, warmup_final_mass
        step = float(kernel.step_size)
        if not math.isfinite(step) or step <= 0:
            raise FloatingPointError(f"chain {chain}: {stage} {i} 的步长非法 {step}")
        trace["stage"].append(0 if stage.lower().startswith("warm") else 1)
        trace["step"].append(step)
        trace["potential_calls"].append(calls - previous_calls)
        trace["acceptance_probability"].append(kernel.iteration_acceptance_probability)
        previous_calls = calls
        draw = rep.to_centered(params["theta"].detach())
        if not torch.isfinite(draw).all():
            fail_invalid("状态样本")
        trace["raw_l2_from_map"].append(float((draw - theta_map).norm()))
        trace["raw_l2_jump"].append(float((draw - previous_draw).norm()))
        previous_draw = draw
        done = len(trace["stage"])
        if done == cfg.warmup:
            warmup_final_mass = current_mass(kernel)
        if trace["stage"][-1] == 1:
            if step != trace["step"][cfg.warmup - 1] or not torch.equal(current_mass(kernel), warmup_final_mass):
                raise RuntimeError("Step size or mass matrix changed during sampling")
            pending.append(draw.cpu().numpy().copy())
            if len(pending) >= cfg.save_every: flush_partial()
        if done == cfg.warmup:
            log(f"[chain {chain}] 预热结束步长 {step:.6g}；预热势能调用 {sum(trace['potential_calls'])}")
        if done % cfg.log_every_nuts == 0 or done == n_iter:
            if trace["stage"][-1] == 0:
                flush_partial()
            el = time.time() - t_start
            recent = trace["potential_calls"][-cfg.log_every_nuts:]
            log(f"  [chain {chain}] {stage} {done}/{n_iter} step={kernel.step_size:.2e} "
                f"势能调用数(近{len(recent)}次) 中位数={int(np.median(recent))} 最大={max(recent)} "
                f"已用 {el / 60:.1f} 分钟，预计还需 {el / done * (n_iter - done) / 60:.1f} 分钟")

    if pyro.__version__ != "1.9.1":
        raise RuntimeError("Pyro 1.9.1 is required by the NUTS trace instrumentation")
    pyro.set_rng_seed(cfg.nuts_seed + chain)
    kernel = TracedNUTS(potential_fn=potential, adapt_step_size=True, adapt_mass_matrix=True, full_mass=False,
                       target_accept_prob=cfg.target_accept, max_tree_depth=cfg.max_tree_depth, jit_compile=False)
    mcmc = MCMC(kernel, num_samples=cfg.samples, warmup_steps=cfg.warmup, initial_params={"theta": init},
                hook_fn=hook, disable_progbar=cfg.no_progbar)
    try:
        mcmc.run()
        flush_partial()
        raw_draws = mcmc.get_samples()["theta"].detach()
        # Use the same single-vector calculation as the draw hook. Batched
        # matrix multiplication can round differently in this ill-scaled map.
        S = torch.stack([rep.to_centered(draw) for draw in raw_draws])
        if S.shape != (cfg.samples, model.D) or not torch.isfinite(S).all():
            raise ValueError("正式样本形状或有限性不符合要求")
        # hook 的样本保存顺序必须与 Pyro 最终输出一致。
        chunks = sorted(journal.glob("draws_*.npz"))
        archived = np.concatenate([np.load(f)["samples"] for f in chunks])
        if not np.array_equal(archived, S.numpy()):
            raise ValueError("周期保存样本与 Pyro 最终样本不一致")
    except BaseException as exc:
        flush_partial()
        atomic_json(status_path, dict(status="interrupted_or_failed", chain=chain, error=repr(exc),
                                     saved_draws=saved, iterations=len(trace["stage"]),
                                     initial_step_size=initial_step_size, total_potential_calls=calls,
                                     elapsed_seconds=time.time()-t_start, exact_resume=False))
        raise

    divergences, accept = None, float("nan")
    try:
        dg = mcmc.diagnostics()
        div = dg.get("divergences", {})
        rate = dg.get("acceptance rate", {})
        if "chain 0" in div: divergences = list(div["chain 0"])
        if "chain 0" in rate: accept = float(rate["chain 0"])
    except Exception as exc:                                  # 不同 Pyro 版本接口略有差异
        log(f"  [chain {chain}] 读取 Pyro 诊断失败：{exc}")
    inv_mass = current_mass(kernel).numpy()
    nl = np.array(trace["potential_calls"])
    st = np.array(trace["stage"])
    samp = nl[st == 1]
    warm = nl[st == 0]
    if int((st == 1).sum()) != cfg.samples or int((st == 0).sum()) != cfg.warmup:
        raise RuntimeError("采样 hook 记录数量与预算不一致")
    if calls != setup_calls + int(nl.sum()):
        raise RuntimeError("势能调用数与逐步追踪不一致")
    budget = 2 ** cfg.max_tree_depth - 1
    if (samp > budget).any():
        raise RuntimeError("Formal potential calls exceed the configured integration budget")
    budget_exhaustion = float((samp == budget).mean())
    warmup_final_step = trace["step"][cfg.warmup - 1] if cfg.warmup else initial_step_size
    elapsed = time.time() - t_start
    log(f"[chain {chain}] 完成: 发散={len(divergences) if divergences is not None else '不可用'}，"
        f"接受率 {accept:.3f}，步长 {trace['step'][-1]:.2e}，势能调用中位数 {np.median(samp):.0f}。"
        "实际树深及预热发散未由公共接口提供，标记不可用。")
    atomic_npz(path, sig=sig, samples=S.numpy(), seed=seed, stage=st, step=np.array(trace["step"]),
               acceptance_probability=np.array(trace["acceptance_probability"]),
               raw_l2_from_map=np.array(trace["raw_l2_from_map"]), raw_l2_jump=np.array(trace["raw_l2_jump"]),
               potential_calls=nl, divergences=np.asarray(divergences if divergences is not None else [], dtype=int),
               divergence_available=divergences is not None, accept=accept, inv_mass=inv_mass,
               budget_exhaustion=budget_exhaustion, potential_call_budget=budget, adaptation_frozen=True,
               initial_step_size=initial_step_size, warmup_final_step_size=warmup_final_step,
               total_potential_calls=calls, setup_potential_calls=setup_calls,
               warmup_potential_calls=int(warm.sum()), sampling_potential_calls=int(samp.sum()),
               hours=elapsed/3600, chain=chain, complete=True)
    atomic_json(status_path, dict(status="completed", chain=chain, saved_draws=saved, exact_resume=False,
                                  divergence_count=None if divergences is None else len(divergences),
                                  tree_depth=None, warmup_divergences=None, acceptance_rate=accept,
                                  potential_call_budget=budget, budget_exhaustion=budget_exhaustion,
                                  formal_mean_acceptance_probability=float(np.mean(trace["acceptance_probability"][cfg.warmup:])),
                                  adaptation_frozen=True,
                                  initial_step_size=initial_step_size, warmup_final_step_size=warmup_final_step,
                                  total_potential_calls=calls, setup_potential_calls=setup_calls,
                                  warmup_potential_calls=int(warm.sum()), sampling_potential_calls=int(samp.sum()),
                                  elapsed_seconds=elapsed, initial_checks=initial_check,
                                  final_sha256=file_sha(path)))


# =============================================================================
# 8. 收敛诊断（Vehtari et al. 2021：rank-normalized split-R̂、bulk/tail ESS）
# =============================================================================
def curve_metrics(pred, true, t):
    err = pred - true
    out = dict(rmse=float(np.sqrt(np.mean(err ** 2))), max_abs=float(np.abs(err).max()),
               corr=(float(np.corrcoef(pred, true)[0, 1]) if np.std(true) > 1e-12 and np.std(pred) > 1e-12 else None))
    for i, (a, b) in enumerate(SEGS):
        sel = (t >= a) & ((t <= b) if i == len(SEGS) - 1 else (t < b))
        out[f"rmse_{a}_{b}"] = float(np.sqrt(np.mean(err[sel] ** 2)))
    return out


def interval_metrics(draws, truth, t):
    lo, med, hi = np.percentile(draws, [2.5, 50, 97.5], axis=0)
    mean = draws.mean(0)
    inside = (truth >= lo) & (truth <= hi)
    out = dict(coverage=float(inside.mean()), width=float((hi - lo).mean()), **curve_metrics(mean, truth, t))
    for i, (a, b) in enumerate(SEGS):
        sel = (t >= a) & ((t <= b) if i == len(SEGS) - 1 else (t < b))
        out[f"cov_{a}_{b}"] = float(inside[sel].mean())
        out[f"width_{a}_{b}"] = float((hi - lo)[sel].mean())
    return out, dict(lo=lo, med=med, hi=hi, mean=mean)


def movement_metrics(draws, anchor, prefix):
    from_anchor = np.sqrt(np.mean((draws - anchor) ** 2, axis=1))
    between_draws = np.sqrt(np.mean(np.diff(draws, axis=0) ** 2, axis=1))
    return {f"{prefix}_rmse_to_map_median": float(np.median(from_anchor)),
            f"{prefix}_successive_draw_rmse_median": float(np.median(between_draws))}


@torch.no_grad()
def derived(model, theta, chunk=400):
    t_eval = torch.tensor(model.t_eval)
    out = dict(alpha=[], beta=[], u=[], u_days=[], p=[], e0=[])
    for i in range(0, theta.shape[0], chunk):
        P = model.unpack(torch.tensor(theta[i:i + chunk]))
        out["alpha"].append(model.alpha_B(P["a"], model.Ba_eval).numpy())
        out["beta"].append(model.beta_B(P["b"], model.Bb_eval).numpy())
        out["u"].append(model.state_batch(P, t_eval).numpy())
        out["u_days"].append(model.state_batch(P, model.t_obs_all).numpy())
        out["p"].append(model.p_exp(P["p"][:, 0]).numpy())
        out["e0"].append(model.e0_value(P).numpy())
    return {k: np.concatenate(v) for k, v in out.items()}


LOGPOST_LABELS = ("total", "data", "physical", "network_prior",
                  "alpha_prior", "beta_prior", "p_prior", "e0_prior")


@torch.no_grad()
def log_post_terms(model, theta, log):
    rows = []
    t0 = time.time()
    for i in range(theta.shape[0]):
        L = model.losses(model.unpack(torch.tensor(theta[i])))
        rows.append([-float(model.total(L)), -float(L["data"]), -float(model.cfg.w_phys * L["phys"].sum()),
                     -float(model.cfg.w_reg * L["reg"]),
                     *[-float(L[f"pen_{k}"]) for k in ("a", "b", "p", "e0")]])
        if (i + 1) % 2000 == 0:
            log(f"    log 后验项 {i + 1}/{theta.shape[0]} [{time.time() - t0:.0f}s]")
    return np.array(rows)


def diagnose(model, data, cfg, log, a_true, b_true):
    import arviz as az
    files = [(c, Path(cfg.out) / "chains" / f"chain_{c}.npz") for c in cfg.chains]
    sig = signature(cfg)
    chains = []
    for c, f in files:
        if not f.is_file(): raise FileNotFoundError(f"缺少正式链 {f}；不合并部分链")
        with np.load(f, allow_pickle=False) as z:
            q = {k: z[k] for k in z.files}
        if str(q["sig"]) != sig or not bool(q["complete"]) or int(q["chain"]) != c or int(q["seed"]) != c:
            raise ValueError(f"链 {c} 配置不一致或未完成")
        if q["samples"].shape != (cfg.samples, model.D) or not np.isfinite(q["samples"]).all():
            raise ValueError(f"链 {c} 样本损坏或数量不符")
        chains.append((c, q))
    n, C = cfg.samples, len(chains)
    ids = [c for c, _ in chains]
    theta = np.concatenate([z["samples"] for _, z in chains])
    t_eval = model.t_eval
    dv = derived(model, theta)
    lp = log_post_terms(model, theta, log)
    out = Path(cfg.out)
    joint = {k: v.reshape(C, n, *v.shape[1:]) for k, v in dv.items()}
    atomic_npz(out / "joint_posterior_samples.npz", chains=ids, t_eval=t_eval, t_obs=data["t_obs"],
               theta=theta.reshape(C, n, model.D), logpost_terms=lp.reshape(C, n, -1),
               logpost_labels=LOGPOST_LABELS, state_order=list(COMP), **joint)
    param_q = np.percentile(theta, [2.5, 50, 97.5], axis=0)
    p_q = np.percentile(dv["p"], [2.5, 50, 97.5])
    atomic_npz(out / "parameter_posterior_summary.npz", theta_mean=theta.mean(0),
               theta_median=param_q[1], theta_lo=param_q[0], theta_hi=param_q[2],
               groups=list(model.slices), group_slices=list(model.slices.values()),
               p_mean=dv["p"].mean(), p_median=p_q[1], p_lo=p_q[0], p_hi=p_q[2])
    traj_eval = np.stack([np.interp(t_eval, data["t_fine"], data["u_fine"][:, k]) for k in range(4)], 1)
    step = 1
    groups = OrderedDict(alpha=dv["alpha"], beta=dv["beta"],
                         **{c: dv["u"][:, :, k] for k,c in enumerate(COMP)},
                         **{f"param_{k}": theta[:, a:b] for k,(a,b) in model.slices.items()},
                         logpost_terms=lp)
    diag, diag_arrays = {}, {}
    target_ess = 100 * C
    for name, x in groups.items():
        x = x.reshape(C, n, -1)
        # 已知硬初值才属于结构性常量；其余恒定样本视为诊断失败。
        structural = np.zeros(x.shape[2], dtype=bool)
        if name in COMP and len(name) == 1 and (not model.learn_e0 or name in "IR"):
            structural[0] = True
        if name == "logpost_terms" and not model.learn_e0:
            structural[LOGPOST_LABELS.index("e0_prior")] = True
        active = ~structural
        r = np.full(x.shape[2], np.nan); b = r.copy(); t = r.copy()
        constant_in_a_chain = np.any(np.ptp(x, axis=1) == 0, axis=0)
        for j in np.where(active)[0]:
            if n < 4 or constant_in_a_chain[j]:
                continue
            a = x[:,:,j]
            if C >= 2: r[j] = float(az.rhat(a, method="rank"))
            b[j] = float(az.ess(a, method="bulk")); t[j] = float(az.ess(a, method="tail", prob=(0.05, 0.95)))
        valid = active & np.isfinite(b) & np.isfinite(t) & (np.isfinite(r) if C >= 2 else True)
        ok = bool(C >= 2 and np.all(valid[active]) and np.all(r[active] < 1.01)
                  and np.all(b[active] >= target_ess) and np.all(t[active] >= target_ess))
        def extreme(v, fn):
            v = v[active & np.isfinite(v)]
            return float(fn(v)) if len(v) else None
        diag[name] = dict(max_rhat=extreme(r,np.max), min_bulk_ess=extreme(b,np.min),
                          min_tail_ess=extreme(t,np.min), structural_constant=int(structural.sum()),
                          constant_in_a_chain=int((active & constant_in_a_chain).sum()),
                          invalid=int((active & ~valid).sum()), passed=ok, dimensions=int(x.shape[2]))
        diag_arrays.update({f"{name}_rhat":r, f"{name}_bulk":b, f"{name}_tail":t, f"{name}_structural":structural,
                            f"{name}_constant_in_a_chain":active & constant_in_a_chain})
        log(f"[诊断] {name}: {diag[name]}")
    atomic_npz(out / "diagnostics_all.npz", t_eval=t_eval, logpost_labels=LOGPOST_LABELS, **diag_arrays)
    r_alpha, r_beta = diag_arrays["alpha_rhat"], diag_arrays["beta_rhat"]
    sampler = []
    for i, (c, z) in enumerate(chains):
        formal = z["stage"] == 1
        samp = z["potential_calls"][formal]
        warmup_steps = z["step"][~formal]
        n_divergent = int(z["divergences"].size) if bool(z["divergence_available"]) else None
        row = dict(chain=c, seed=int(z["seed"]), divergences=n_divergent,
                   divergence_rate=None if n_divergent is None else n_divergent / n,
                   accept=float(z["accept"]), step=float(z["step"][-1]),
                   unique_draws=int(np.unique(z["samples"], axis=0).shape[0]),
                   initial_step_size=float(z["initial_step_size"]),
                   warmup_final_step_size=float(z["warmup_final_step_size"]),
                   warmup_step_min=float(warmup_steps.min()) if warmup_steps.size else None,
                   warmup_step_max=float(warmup_steps.max()) if warmup_steps.size else None,
                   total_potential_calls=int(z["total_potential_calls"]),
                   setup_potential_calls=int(z["setup_potential_calls"]),
                   warmup_potential_calls=int(z["warmup_potential_calls"]),
                   sampling_potential_calls=int(z["sampling_potential_calls"]),
                   potential_calls_median=float(np.median(samp)), potential_calls_max=int(samp.max()),
                   potential_call_budget=int(z["potential_call_budget"]), budget_exhaustion=float(z["budget_exhaustion"]),
                   formal_acceptance_probability_mean=float(z["acceptance_probability"][formal].mean()),
                   adaptation_frozen=bool(z["adaptation_frozen"]),
                   raw_l2_from_map_median=float(np.median(z["raw_l2_from_map"][formal])),
                   raw_l2_jump_median=float(np.median(np.linalg.norm(np.diff(z["samples"], axis=0), axis=1))),
                   tree_depth=None, frac_max_depth=None, warmup_divergences=None,
                   elapsed_seconds=float(z["hours"]) * 3600, hours=float(z["hours"]))
        with np.load(cfg.inputs / f"map_seed{c}.npz", allow_pickle=False) as anchor:
            for name in ("alpha", "beta"):
                row.update(movement_metrics(joint[name][i], anchor[name][0], name))
        sampler.append(row); log(f"chain {c}: {row}")
    convergence_passed = all(v["passed"] for v in diag.values()) and all(
        x["divergences"] == 0 and math.isfinite(x["accept"]) and x["unique_draws"] > 1 for x in sampler
    )
    max_hours = max(item["hours"] for item in sampler)
    total_calls = sum(item["total_potential_calls"] for item in sampler)
    formal_calls = sum(item["sampling_potential_calls"] for item in sampler)
    efficiency = dict(parallel_sampler_hours=max_hours, total_potential_calls=total_calls,
                      formal_potential_calls=formal_calls)

    with (Path(cfg.out) / "diagnostics.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["group", "index", "day", "rhat", "bulk_ess", "tail_ess", "structural",
                         "bulk_ess_per_parallel_hour", "tail_ess_per_parallel_hour",
                         "bulk_ess_per_total_call", "tail_ess_per_total_call",
                         "bulk_ess_per_formal_call", "tail_ess_per_formal_call"])
        for name, metrics in diag.items():
            def ratio(value, denominator):
                return float(value / denominator) if np.isfinite(value) and denominator > 0 else None

            r = diag_arrays[f"{name}_rhat"]
            bulk, tail = diag_arrays[f"{name}_bulk"], diag_arrays[f"{name}_tail"]
            structural = diag_arrays[f"{name}_structural"]
            for i in range(metrics["dimensions"]):
                label = LOGPOST_LABELS[i] if name == "logpost_terms" else i
                writer.writerow([name, label, t_eval[i] if name in ("alpha", "beta", *COMP) else None,
                                 clean_json(r[i]), clean_json(bulk[i]), clean_json(tail[i]), structural[i],
                                 ratio(bulk[i], max_hours), ratio(tail[i], max_hours),
                                 ratio(bulk[i], total_calls), ratio(tail[i], total_calls),
                                 ratio(bulk[i], formal_calls), ratio(tail[i], formal_calls)])
            for key in ("bulk", "tail"):
                value = metrics[f"min_{key}_ess"]
                for label, scale in (("parallel_hour", max_hours), ("total_call", total_calls),
                                     ("formal_call", formal_calls)):
                    metrics[f"min_{key}_ess_per_{label}"] = ratio(value, scale) if value is not None else None
    log(f"R-hat/ESS/正式发散门槛: {convergence_passed}；真实树深不可用，不能宣称完整采样验收通过")

    # ---- 区间与精度 ----
    truths = dict(alpha=a_true, beta=b_true, S=traj_eval[:, 0], E=traj_eval[:, 1],
                  I=traj_eval[:, 2], R=traj_eval[:, 3])
    draws = dict(alpha=dv["alpha"], beta=dv["beta"], S=dv["u"][:, :, 0], E=dv["u"][:, :, 1],
                 I=dv["u"][:, :, 2], R=dv["u"][:, :, 3])
    pooled, bands, per_chain = {}, {}, {}
    for k in draws:
        pooled[k], bands[k] = interval_metrics(draws[k], truths[k], t_eval)
        peak = float(np.abs(truths[k]).max())
        pooled[k]["peak_scaled_rmse"] = pooled[k]["rmse"] / peak if peak > 0 else None
        per_chain[k] = [interval_metrics(draws[k][j * n:(j + 1) * n], truths[k], t_eval)[0] for j in range(C)]
    for k in ("alpha", "beta", *COMP):
        m = pooled[k]
        log(f"  {k}: 后验均值 RMSE={m['rmse']:.5f}  95% 区间覆盖率={m['coverage']:.3f}  平均宽度={m['width']:.5f}")
        log("      分段覆盖率 " + " ".join(f"{a}-{b}:{m[f'cov_{a}_{b}']:.2f}" for a, b in SEGS)
            + " | 分段宽度 " + " ".join(f"{m[f'width_{a}_{b}']:.4f}" for a, b in SEGS))
        log("      逐链 RMSE " + " ".join(f"{pc['rmse']:.5f}" for pc in per_chain[k])
            + " | 逐链覆盖率 " + " ".join(f"{pc['coverage']:.2f}" for pc in per_chain[k])
            + " | 逐链宽度 " + " ".join(f"{pc['width']:.5f}" for pc in per_chain[k]))
    chain_means = {k: np.stack([draws[k][j * n:(j + 1) * n].mean(0) for j in range(C)]) for k in ("alpha", "beta")}
    spread = {k: float(chain_means[k].std(0).mean()) for k in chain_means}
    log(f"  链间后验均值离散度（随时间平均的标准差）：alpha={spread['alpha']:.5f} beta={spread['beta']:.5f}")

    # I/R 后验预测覆盖率（状态 + 观测噪声）
    rng = np.random.default_rng(0)
    pred_cov, pred_bands = {}, {}
    for c in cfg.obs:
        k = COMP.index(c)
        rep = dv["u_days"][:, :, k] + rng.normal(size=dv["u_days"][:, :, k].shape) * data["sd_obs"][:, k]
        rep = np.clip(rep, 0.0, None)  # 与生成数据的非负裁剪一致；训练仍为高斯近似
        lo, hi = np.percentile(rep, [2.5, 97.5], axis=0)
        pred_bands.update({f"{c}_lo":lo, f"{c}_hi":hi, f"{c}_mean":rep.mean(0)})
        y = data["y_obs"][:, k]
        pred_cov[c] = float(((y >= lo) & (y <= hi))[1:].mean())
    log("  观测的后验预测 95% 覆盖率（理想约 0.95）：" + " ".join(f"{c}={v:.3f}" for c, v in pred_cov.items()))
    log(f"  p 后验均值 {dv['p'].mean():.3f} [{np.percentile(dv['p'], 2.5):.3f}, {np.percentile(dv['p'], 97.5):.3f}]"
        + (f" | E0 后验均值 {dv['e0'].mean() * cfg.N:.1f} 人 [{np.percentile(dv['e0'], 2.5) * cfg.N:.1f}, "
           f"{np.percentile(dv['e0'], 97.5) * cfg.N:.1f}]（真值 {cfg.E0:.0f}）" if model.learn_e0 else ""))

    map_rmse = []
    for s in sorted({row["seed"] for row in sampler}):
        f = cfg.inputs / f"map_seed{s}_metrics.json"
        if os.path.exists(f):
            with open(f, encoding="utf-8") as fh:
                mm = json.load(fh)["metrics"]
            map_rmse.append((s, mm["alpha"]["rmse"], mm["beta"]["rmse"]))
    if map_rmse:
        log("  对照 MAP（PINN）RMSE：" + " ".join(f"seed{s}: a={a:.5f} b={b:.5f}" for s, a, b in map_rmse))

    ac = dv["alpha"] - dv["alpha"].mean(0); bc = dv["beta"] - dv["beta"].mean(0)
    den = np.sqrt((ac**2).sum(0)*(bc**2).sum(0))
    corr_ab = np.divide((ac*bc).sum(0), den, out=np.full_like(den,np.nan), where=den>0)
    with open(Path(cfg.out)/"alpha_beta_correlation.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(["time", "posterior_corr_alpha_beta"]); w.writerows(zip(t_eval,corr_ab))
    corr_segments = {}
    for i,(a,b) in enumerate(SEGS):
        mask = (t_eval>=a)&((t_eval<=b) if i==len(SEGS)-1 else (t_eval<b))&np.isfinite(corr_ab)
        corr_segments[f"{a}_{b}"] = float(np.mean(np.abs(corr_ab[mask]))) if mask.any() else None
    atomic_npz(Path(cfg.out)/"predictive_bands.npz", t=data["t_obs"], **pred_bands)
    if not cfg.validation_only:
        baseline_path = cfg.inputs.parent / "validation" / "v3_formal_baseline.json"
        baseline = json.loads(baseline_path.read_text(encoding="utf-8"))
        comparison = {}
        for k in ("alpha", "beta", *COMP):
            comparison[k] = dict(
                v3_curve=baseline["pooled"][k], v4_curve=pooled[k],
                v3_diagnostics=baseline["diagnostics"][k], v4_diagnostics=diag[k],
            )
        comparison["parameter_diagnostics"] = {
            name: dict(v3=baseline["diagnostics"][name], v4=diag[name])
            for name in diag if name.startswith("param_")
        }
        comparison["sampler"] = dict(v3=baseline["sampler"], v4=sampler,
                                     v3_efficiency=baseline["efficiency"], v4_efficiency=efficiency)
        atomic_json(out / "v3_v4_formal_comparison.json", comparison)
    summary = dict(chains=ids, n_per_chain=n, diagnostics=diag, sampler=sampler, pooled=pooled,
                   efficiency=efficiency, preconditioner_sha256=cfg.preconditioner_sha256,
                   diagnostic_thresholds_passed=convergence_passed, full_sampler_validation="incomplete_tree_depth_unavailable",
                   interval_status="validation_only" if cfg.validation_only else "two_chain_pilot",
                   validation_only=cfg.validation_only,
                   posterior_corr_abs_mean_by_segment=corr_segments, predictive_scope="in_sample_clipped_replications",
                   per_chain=per_chain, chain_mean_spread=spread, predictive_coverage=pred_cov,
                   p=[float(dv["p"].mean()), float(np.percentile(dv["p"], 2.5)), float(np.percentile(dv["p"], 97.5))],
                   p_median=float(p_q[1]),
                   e0=([float(v) * cfg.N for v in (dv["e0"].mean(), np.percentile(dv["e0"], 2.5),
                                                   np.percentile(dv["e0"], 97.5))] if model.learn_e0 else None))
    atomic_json(os.path.join(cfg.out, "posterior_summary.json"), summary)
    atomic_npz(os.path.join(cfg.out, "posterior_summary.npz"), t_eval=t_eval, data_seed=cfg.data_seed,
             **{f"{k}_true": truths[k] for k in truths},
             **{f"{k}_{q}": bands[k][q] for k in bands for q in ("lo", "med", "hi", "mean")},
             **{f"{k}_chain_means": v for k, v in chain_means.items()},
             rhat_alpha=r_alpha, rhat_beta=r_beta, corr_alpha_beta=corr_ab, t_diag=t_eval[::step],
             logpost=lp[:, 0].reshape(C, n), sig=sig, diagnostics_passed=convergence_passed)
    plot_posterior(cfg, data, t_eval, truths, bands, chain_means, dv, lp[:, 0].reshape(C, n), ids,
                   t_eval[::step], r_alpha, r_beta, os.path.join(cfg.out, "posterior.png"),
                   provisional=not convergence_passed)
    plot_pilot_outputs(Path(cfg.out), data, t_eval, truths, bands, chain_means, chains, not convergence_passed)
    log(f"saved to {cfg.out}/posterior_summary.json, posterior.png")


# =============================================================================
# 10. 多份噪声数据的覆盖率汇总
# =============================================================================
SERIES = ("#2c72bf", "#df6740", "#20a77a", "#9366ab")
INK, MUTED, GRID = "#252824", "#88877d", "#e6e4dd"


def plot_posterior(cfg, data, t, truths, bands, chain_means, dv, lp, ids, t_diag, r_alpha, r_beta, path,
                   provisional=False):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": MUTED,
                         "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED, "axes.grid": True,
                         "grid.color": GRID, "grid.linewidth": 0.6, "font.size": 9, "axes.titlesize": 10,
                         "axes.titlecolor": INK, "legend.frameon": False})
    fig, ax = plt.subplots(2, 3, figsize=(17, 9))
    if provisional:
        fig.suptitle("Provisional 95% intervals | sampling diagnostics failed", color="#933e2a", fontsize=13)
    band_label = "95% draw interval" if provisional else "95% credible interval"

    def band_panel(a, k, color, title):
        b = bands[k]
        a.fill_between(t, b["lo"], b["hi"], color=color, alpha=0.22, lw=0, label=band_label)
        a.plot(t, b["mean"], color=color, lw=2, label="posterior mean")
        a.plot(t, truths[k], color=INK, lw=1.5, ls="--", label="true")
        a.set_title(title)
        a.set_xlabel("day")

    band_panel(ax[0, 0], "alpha", SERIES[0], "alpha(t)")
    for j, m in enumerate(chain_means["alpha"]):
        ax[0, 0].plot(t, m, color=MUTED, lw=0.8, label="chain means" if j == 0 else None)
    ax[0, 0].legend()
    band_panel(ax[0, 1], "beta", SERIES[1], "beta(t)")
    for j, m in enumerate(chain_means["beta"]):
        ax[0, 1].plot(t, m, color=MUTED, lw=0.8, label="chain means" if j == 0 else None)
    ax[0, 1].legend()
    band_panel(ax[0, 2], "E", SERIES[2], "E(t)" + ("  (unobserved)" if "E" not in cfg.obs else ""))
    ax[0, 2].legend()

    a = ax[1, 0]
    for c, col in zip(cfg.obs, SERIES):
        k = COMP.index(c)
        a.fill_between(t, bands[c]["lo"], bands[c]["hi"], color=col, alpha=0.25, lw=0)
        a.plot(t, bands[c]["mean"], color=col, lw=1.5, label=f"{c} posterior")
        a.scatter(data["t_obs"], data["y_obs"][:, k], s=7, color=col, alpha=0.5, lw=0)
    a.set_yscale("log")
    a.set_title("observed compartments (dots) and posterior")
    a.set_xlabel("day")
    a.legend()

    a = ax[1, 1]
    for j, cid in enumerate(ids):
        a.plot(lp[j], color=SERIES[j] if len(ids) <= len(SERIES) else MUTED, lw=0.8, label=f"chain {cid}")
    a.set_title("log posterior trace (sampling phase)")
    a.set_xlabel("draw")
    a.legend()

    a = ax[1, 2]
    if len(ids) > 1 and (np.isfinite(r_alpha).any() or np.isfinite(r_beta).any()):
        a.plot(t_diag, r_alpha, color=SERIES[0], lw=1.5, label="alpha(t)")
        a.plot(t_diag, r_beta, color=SERIES[1], lw=1.5, label="beta(t)")
        a.axhline(1.01, color=MUTED, lw=1, ls="--", label="1.01")
        a.legend()
    else:
        a.text(0.5, 0.5, "R-hat unavailable", ha="center", va="center", transform=a.transAxes)
        a.set_yticks([])
    a.set_title("rank-normalized split R-hat over time")
    a.set_xlim(t[0], t[-1])
    a.set_xlabel("day")

    fig.tight_layout(rect=(0, 0, 1, 0.96 if provisional else 1))
    fig.savefig(path, dpi=300)
    plt.close(fig)


# =============================================================================
# 12. 主流程
# =============================================================================
def plot_pilot_outputs(out, data, t, truths, bands, chain_means, chains, provisional):
    import matplotlib.pyplot as plt

    band_label = "95% draw interval" if provisional else "95% credible interval"
    mean_label = "Draw mean" if provisional else "Posterior mean"

    def save(fig, filename):
        if provisional and filename != "nuts_step_size.png":
            fig.suptitle("Provisional intervals | sampling diagnostics failed", color="#933e2a", fontsize=11)
        fig.savefig(out / filename, dpi=300, facecolor="white")
        plt.close(fig)

    def show_band(ax, key, color, hi):
        mask = t <= hi
        x = t[mask]
        b = bands[key]
        ax.fill_between(x, b["lo"][mask], b["hi"][mask], color=color, alpha=.22, label=band_label)
        ax.plot(x, b["mean"][mask], color=color, lw=1.8, label=mean_label)
        ax.plot(x, truths[key][mask], "--", color=INK, lw=1.4, label="Synthetic truth")
        ax.set(xlim=(t[0], hi), xlabel="Day")

    for key, color in zip(("alpha", "beta"), SERIES):
        for hi, suffix in ((t[-1], "posterior"), (20, "first20")):
            fig, ax = plt.subplots(figsize=(7.8, 4.4), layout="constrained")
            show_band(ax, key, color, hi)
            ax.set_ylabel(rf"$\{key}(t)$")
            ax.legend()
            save(fig, f"{key}_{suffix}.png")

    fig, axes = plt.subplots(2, 2, figsize=(10.6, 7.1), layout="constrained")
    for j, (key, ax) in enumerate(zip(COMP, axes.flat)):
        if key in "IR":
            ax.scatter(data["t_obs"][1:], data["y_obs"][1:, j], s=8, lw=0, alpha=.35, color=MUTED,
                       label="Observations")
        show_band(ax, key, SERIES[j], t[-1])
        ax.set(title=key, ylabel="Population fraction")
        ax.legend(fontsize=8)
    save(fig, "state_posterior.png")

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.4), layout="constrained")
    for key, ax in zip(("alpha", "beta"), axes):
        ax.plot(t, truths[key], "--", color=INK, lw=1.4, label="Synthetic truth")
        for j, ((chain, _), values) in enumerate(zip(chains, chain_means[key])):
            ax.plot(t, values, lw=1.6, color=SERIES[j % len(SERIES)], label=f"Chain {chain} mean")
        ax.set(xlabel="Day", ylabel=rf"$\{key}(t)$", xlim=(t[0], t[-1]))
        ax.legend()
    save(fig, "chain_functions.png")

    fig, ax = plt.subplots(figsize=(9.5, 4.4), layout="constrained")
    warmup_count = int((chains[0][1]["stage"] == 0).sum())
    ax.axvspan(0, warmup_count, color=GRID, alpha=.35, label="Warmup")
    ax.axvline(warmup_count, color=MUTED, lw=.8, ls=":")
    for j, (chain, record) in enumerate(chains):
        steps = np.r_[float(record["initial_step_size"]), record["step"]]
        ax.plot(np.arange(len(steps)), steps, lw=1.25, color=SERIES[j % len(SERIES)], label=f"Chain {chain}")
    ax.set(xlabel="Iteration (0 = after Pyro setup)", ylabel="Step size", yscale="log",
           xlim=(0, len(chains[0][1]["step"])))
    ax.legend()
    save(fig, "nuts_step_size.png")


def load_inputs(cfg):
    meta = json.loads((cfg.inputs / "model.json").read_text(encoding="utf-8"))
    cfg.model_config = meta["model"]
    v3 = json.loads((cfg.inputs / "v3_maps" / "model.json").read_text(encoding="utf-8"))
    if set(cfg.model_config) != set(MODEL_KEYS) or cfg.model_config != dict(v3["model"], w_reg=0.1):
        raise ValueError("Incomplete input model configuration")
    if meta["float_precision"] != "float64" or meta["formal"] != v3["formal"]:
        raise ValueError("Unexpected pilot precision or formal sampling profile")
    for key, value in cfg.model_config.items():
        setattr(cfg, key, value)
    for name, digest in meta["file_sha256"].items():
        if file_sha(cfg.inputs / name) != digest:
            raise ValueError(f"Input checksum mismatch: {name}")
    cfg.input_sha256 = meta["file_sha256"]
    with np.load(cfg.inputs / "data.npz", allow_pickle=False) as archive:
        old = json.loads(str(archive["sig"]))
        if old.get("schema_version") != LEGACY_MAP_VERSION or any(old[k] != getattr(cfg, k) for k in DATA_KEYS):
            raise ValueError("The archived data model does not match the pilot model")
        data = {k: archive[k] for k in archive.files if k != "sig"}
    cfg.data_sha256 = data_sha(data)
    if cfg.data_sha256 != meta["data_sha256"]:
        raise ValueError("Data arrays do not match the original pilot")
    model = SplineFracSEIRBPINN(data, cfg)
    if model.D != 1281 or model.learn_e0:
        raise ValueError("This run requires the fixed 1281-dimensional Experiment C model")
    maps, objectives = {}, {}
    for seed in (0, 1):
        with np.load(cfg.inputs / f"map_seed{seed}.npz", allow_pickle=False) as archive:
            meta_map = json.loads(str(archive["sig"]))
            if meta_map != dict(schema_version=VERSION, data_sha256=cfg.data_sha256,
                                model=cfg.model_config, seed=seed):
                raise ValueError(f"MAP {seed} posterior signature mismatch")
            theta = torch.from_numpy(archive["theta"])
        if theta.shape != (model.D,) or theta.dtype != torch.float64 or not torch.isfinite(theta).all():
            raise ValueError(f"MAP {seed} parameters invalid")
        with torch.no_grad():
            objective = float(model.neg_log_post(model.unpack(theta)))
        if abs(objective - meta["map_neg_log_post"][str(seed)]) > 1e-8:
            raise ValueError(f"MAP {seed} objective mismatch: {objective}")
        maps[seed], objectives[seed] = theta, objective
    return model, data, maps, objectives


def get_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", required=True, choices=("build", "validate", "nuts", "diagnose"))
    parser.add_argument("--inputs", type=Path, default=Path(__file__).resolve().parent / "inputs")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--chains", nargs="+", type=int, choices=(0, 1), default=[0, 1])
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--jacobian_chunk", type=int, default=16)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--smoke", action="store_true", help="Interface test: 4 warmup + 4 draws, depth 2")
    mode.add_argument("--short", action="store_true", help="Local pilot: 35 warmup + 10 draws, depth 9")
    cfg = parser.parse_args()
    cfg.inputs = cfg.inputs.resolve()
    cfg.out = cfg.out.resolve()
    if len(set(cfg.chains)) != len(cfg.chains) or min(cfg.threads, cfg.jacobian_chunk) <= 0:
        parser.error("Invalid chain list, threads or Jacobian block size")
    if cfg.stage == "diagnose" and sorted(cfg.chains) != [0, 1]:
        parser.error("Diagnose requires both chains")
    if cfg.out == cfg.inputs or cfg.inputs in cfg.out.parents:
        parser.error("The immutable inputs directory cannot be used for results")
    cfg.seeds = [0, 1]
    cfg.validation_only = cfg.smoke or cfg.short
    budgets = {"smoke": (4, 4, 2, 2), "short": (35, 10, 9, 5), "formal": (1000, 300, 9, 25)}
    profile = "smoke" if cfg.smoke else "short" if cfg.short else "formal"
    cfg.warmup, cfg.samples, cfg.max_tree_depth, cfg.save_every = budgets[profile]
    cfg.nuts_seed, cfg.target_accept = 100, 0.9
    cfg.log_every_nuts, cfg.no_progbar = (2 if cfg.smoke else 5 if cfg.short else 25), True
    return cfg


def main():
    cfg = get_args()
    torch.set_num_threads(cfg.threads)
    cfg.out.mkdir(parents=True, exist_ok=True)
    log_path = cfg.out / f"log_{cfg.stage}_{os.getpid()}_{uuid.uuid4().hex[:8]}.txt"
    with log_path.open("w", encoding="utf-8") as stream:
        def log(msg):
            print(msg, flush=True)
            stream.write(msg + "\n")
            stream.flush()

        log(f"stage={cfg.stage}; threads={cfg.threads}; dtype=float64; validation_only={cfg.validation_only}")
        model, data, maps, objectives = load_inputs(cfg)
        log(f"V4 MAP 0/1 energies: {objectives[0]:.9f}, {objectives[1]:.9f}")
        if cfg.stage == "build":
            for chain in cfg.chains:
                build_preconditioner(model, cfg, maps, chain, log)
            return
        reps = load_preconditioner(cfg, model, maps)
        if cfg.stage == "validate":
            validation(model, reps, maps, cfg, log)
        elif cfg.stage == "nuts":
            log(f"NUTS: {cfg.warmup}+{cfg.samples}, depth={cfg.max_tree_depth}, "
                f"target_accept={cfg.target_accept}, archive_every={cfg.save_every}, float64")
            for chain in cfg.chains:
                run_chain(model, cfg, reps[chain], maps, chain, log)
        else:
            a = alpha_true_fn(model.t_eval, cfg.alpha_profile)
            b = beta_true_fn(model.t_eval)
            diagnose(model, data, cfg, log, a, b)
            result = cfg.out / "posterior_summary.json"
            atomic_json(cfg.out / "COMPLETE.json", dict(status="completed", summary_sha256=file_sha(result),
                                                        chains=cfg.chains, validation_only=cfg.validation_only))


if __name__ == "__main__":
    main()


