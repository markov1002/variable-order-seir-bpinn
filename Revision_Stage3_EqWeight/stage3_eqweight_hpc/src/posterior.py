"""Export chain-aligned EqWeight results and formal numerical diagnostics."""
import arviz as az
import numpy as np
import torch
import xarray as xr

from .fix1.common import write_csv, write_json
from .fix1.diagnostics import autocorrelation, metrics
from .fix1.geometry import arrays
from .fix1.model import gaussian_nll

DIAGNOSTICS = ("rank_rhat", "folded_rhat", "bulk_ess", "tail_ess")


@torch.no_grad()
def evaluate(last, theta):
    shape = theta.shape[:2]
    flat = theta.reshape(-1,theta.shape[-1])
    parts = []
    for section in np.array_split(flat, max(1,(len(flat)+127)//128)):
        x = torch.from_numpy(section)
        p = last.parts(x)
        a,b,u = last.predict(x)
        mu,sd = last.observation(p,last.obs)
        loglik = -gaussian_nll(last.model.y_obs,mu,sd)
        eta = last.model.eta({"eta":p["eta"]})
        parts.append(tuple(v.numpy() for v in (a,b,u,mu,sd,loglik,u[:,0,1],eta)))
    names = ("alpha","beta","state","mean_ir","sd_ir","log_likelihood_ir","e0","eta")
    return {key:np.concatenate([p[j] for p in parts]).reshape(*shape,*parts[0][j].shape[1:])
            for j,key in enumerate(names)}


def parameter_diagnostics(groups):
    rows = []
    finite = {k: [] for k in DIAGNOSTICS}
    failed = 0
    deterministic = 0
    for name, values, constant in groups:
        flat = values.reshape(*values.shape[:2],-1)
        mask = np.broadcast_to(constant,(flat.shape[-1],))
        result = np.full((len(DIAGNOSTICS),flat.shape[-1]),np.nan)
        take = np.flatnonzero(~mask)
        for start in range(0,len(take),64):
            idx = take[start:start+64]
            series = flat[...,idx]
            variable = (np.isfinite(series).all(axis=(0,1)) &
                        np.all(np.ptp(series,axis=1)>0,axis=0))
            if not variable.any():
                continue
            x = xr.Dataset({"value":(("chain","draw","column"),series[...,variable])})
            for j, (func, mode) in enumerate(((az.rhat,"z_scale"),(az.rhat,"folded"),
                                             (az.ess,"bulk"),(az.ess,"tail"))):
                result[j,idx[variable]] = func(x,method=mode).value.values
        for i, row in enumerate(result.T):
            if mask[i]:
                status = "fixed"
                deterministic += 1
            else:
                ok = bool(np.isfinite(row).all() and max(row[:2])<=1.01 and min(row[2:])>=400)
                status = "pass" if ok else "fail"
                failed += not ok
                for key,val in zip(DIAGNOSTICS,row):
                    if np.isfinite(val):
                        finite[key].append(float(val))
            rows.append((name,i,status,*[float(q) if np.isfinite(q) else "" for q in row]))
    extremes = {key: (max if key.endswith("rhat") else min)(values) if values else None
                for key,values in finite.items()}
    return rows, failed, deterministic, extremes


def export_tier(last, chains, plan, out, target_sha):
    m = last.model
    theta = np.stack([c["theta"] for c in chains])
    z = np.stack([c["z"] for c in chains])
    data = evaluate(last,theta)
    for name,value in data.items():
        if not np.isfinite(value).all():
            raise FloatingPointError(f"Nonfinite derived quantity {name}")
    time = last.eval_t.numpy()
    state_constant = np.zeros(data["state"].shape[2:],dtype=bool)
    state_constant[0,2:] = True
    groups = (("free",theta,False),("alpha",data["alpha"],m.Ka==0),
              ("beta",data["beta"],False),("state_SEIR",data["state"],state_constant.ravel()),
              ("e0",data["e0"],False),("eta",data["eta"],False))
    parameter, failures, fixed, extremes = parameter_diagnostics(groups)
    per_chain = []
    for i,c in enumerate(chains):
        form = c["stage"]==1
        energy = c["energy"][form]
        var = np.var(energy,ddof=1)
        bfmi = float(np.mean(np.diff(energy)**2)/var) if var>0 else None
        per_chain.append(dict(chain=i, seed=int(c["seed"]), ebfmi=bfmi,
                              energy_mean=float(energy.mean()),energy_sd=float(np.sqrt(var)),
                              energy_min=float(energy.min()),energy_max=float(energy.max()),
                              divergences=int(c["divergence"][form].sum()), depth_hits=int(
                                  np.sum(c["attempted_tree_depth"][form]>=plan["max_tree_depth"])),
                              acceptance=float(np.mean(c["acceptance_probability"][form])),
                              total_seconds=float(c["wall_seconds"]),warmup_seconds=float(c["warmup_wall_seconds"]),
                              formal_seconds=float(c["formal_wall_seconds"]),peak_rss_bytes=int(c["peak_rss_bytes"]),
                              formal_potential_calls=int(c["potential_calls"][form].sum())))
    passed = (failures==0 and all(c["divergences"]==0 and c["depth_hits"]==0 and c["ebfmi"] is not None
                                 and c["ebfmi"]>=.3 for c in per_chain))
    summary = dict(model=m.cfg.name,passed=passed,plan=plan,target_sha256=target_sha,n_draws=int(np.prod(theta.shape[:2])),
                   failed_quantities=int(failures),fixed_quantities=fixed,chain_diagnostics=per_chain,**extremes)
    observed = m.counts[1:]
    rng = np.random.default_rng(20261201)
    predictive = data["mean_ir"] + data["sd_ir"] * rng.standard_normal(data["mean_ir"].shape)
    arrays(out/"joint_posterior.npz", theta=theta,z=z,time=time,dates=np.array(m.dates), population=m.cfg.N,
           scored_dates=np.array(m.dates[1:]),observed=observed,predictive_ir=predictive,**data)
    write_csv(out/"parameter_diagnostics.csv", [("quantity","index","status",*DIAGNOSTICS),*parameter])
    flat = [data["alpha"].reshape(-1,len(time)),data["beta"].reshape(-1,len(time)),
            *[data["state"][...,i].reshape(-1,len(time)) for i in range(4)]]
    stats = [np.vstack((x.mean(axis=0),np.median(x,axis=0),np.quantile(x,[.025,.975],axis=0))).T for x in flat]
    headers = [f"{item}_{stat}" for item in ("alpha","beta","S","E","I","R") for stat in ("mean","median","q025","q975")]
    write_csv(out/"trajectories.csv",[("day",*headers),*zip(time,*np.column_stack(stats).T)])
    quality, acf = [], [("channel","lag","acf")]
    for i,ch in enumerate("IR"):
        observed_prop = observed[:,i]/m.cfg.N
        mu = data["mean_ir"][...,i]
        residual = ((observed_prop-mu)/data["sd_ir"][...,i]).mean(axis=(0,1))
        sample = predictive[...,i].reshape(-1,len(observed))*m.cfg.N
        lo,mid,hi = np.quantile(sample,[.025,.5,.975],axis=0)
        row = metrics(observed_prop,mu.mean(axis=(0,1)),m.cfg.N)
        row.update(channel=ch,picp=float(np.mean((lo<=observed[:,i])&(observed[:,i]<=hi))),
                   mpiw_people=float((hi-lo).mean()),standardized_acf1=autocorrelation(residual,1))
        quality.append(row)
        for lag in range(1,15):
            acf.append((ch,lag,autocorrelation(residual,lag)))
        write_csv(out/f"{ch}_predictive.csv",[("date","official","latent_mean_people","predictive_mean","predictive_median",
                 "predictive_q025","predictive_q975","standardized_residual"),
                 *zip(m.dates[1:],observed[:,i],mu.mean(axis=(0,1))*m.cfg.N,sample.mean(axis=0),mid,lo,hi,residual)])
    write_csv(out/"residual_acf.csv",acf)
    write_json(out/"observation.json",quality)
    write_json(out/"diagnostics.json",summary)
    return summary

