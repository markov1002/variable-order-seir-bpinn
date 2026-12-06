"""Implicit SEIR steps on the uniform extension of the Fix1 row-order L1 formula."""
import numpy as np
from scipy.special import gammaln


def continuation(beta_end, beta_start, s_tc, sigma, gamma, days, rule, trend=7.0, damping=7.0):
    beta_end = np.asarray(beta_end, dtype=np.float64)
    beta_start = np.asarray(beta_start, dtype=np.float64)
    s_tc = np.asarray(s_tc, dtype=np.float64)
    if rule not in ("R0", "R1") or np.any(beta_end <= 0) or np.any(beta_start <= 0):
        raise ValueError("Invalid continuation inputs")
    days = np.asarray(days, dtype=np.float64)[None, :]
    log_end = np.log(beta_end)[:, None]
    if rule == "R0":
        tau_gen = 1.0 / sigma + 1.0 / gamma
        beta_eq = gamma / np.maximum(s_tc, 1e-4)
        target = np.minimum(beta_end, beta_eq)
        log_target = np.log(target)[:, None]
        return np.exp(log_target + (log_end - log_target) * np.exp(-days / tau_gen))
    slope = (np.log(beta_end) - np.log(beta_start)) / trend
    return np.exp(log_end - slope[:, None] * damping * np.expm1(-days / damping))


def l1_kernel(orders, count):
    """Uniform lag coefficients without the step-size or gamma factors."""
    order = np.asarray(orders)[:,None]
    j = np.arange(1,count,dtype=np.float64)
    p = 1-order
    tail = np.exp(p*np.log(j))*np.expm1(p*np.log1p(1/j))
    return np.concatenate((np.ones((len(order),1)),tail),axis=1)


def history_base(history, lag):
    n = history.shape[1]
    return (lag[:,n-1,None]*history[:,0] +
            np.einsum("dn,dnk->dk", (lag[:,:n-1]-lag[:,1:n])[:,::-1], history[:,1:]))


def rhs(state, beta, sigma, gamma):
    s,e,i,r = state.T
    flow = beta*s*i
    return np.column_stack((-flow,flow-sigma*e,sigma*e-gamma*i,gamma*i))


def implicit_step(base, weight, beta, sigma, gamma, max_iter=48):
    """Exact elimination of S/E/R, followed by bracketed damped Newton in I."""
    w = weight
    lo = np.zeros(len(base))
    hi = base.sum(axis=1)
    i = base[:,2].copy()
    used = np.zeros(len(i),dtype=np.int16)
    finished = np.zeros(len(i),dtype=bool)

    def residual(z):
        s = w*base[:,0]/(w+beta*z)
        inc = beta*s*z
        e = (w*base[:,1]+inc)/(w+sigma)
        f = (w+gamma)*z - w*base[:,2] - sigma*e
        df = w+gamma - sigma*beta*s*w/((w+sigma)*(w+beta*z))
        return f,df,s,e

    for _ in range(max_iter):
        f,df,s,e = residual(i)
        active = (~finished) & (np.abs(f) > 4e-15)
        finished |= ~active
        if not active.any():
            break
        lo = np.where(active & (f < 0),i,lo)
        hi = np.where(active & (f >= 0),i,hi)
        with np.errstate(divide="ignore",invalid="ignore"):
            proposal = i - f/df
        midpoint = (lo+hi)/2
        proposal = np.where((proposal>lo)&(proposal<hi)&np.isfinite(proposal),proposal,midpoint)
        # Backtracking in the Newton direction. Bisection is the bracket fallback.
        for _ in range(9):
            new_f = residual(proposal)[0]
            bad = active & (np.abs(new_f)>np.abs(f))
            if not bad.any():
                break
            proposal = np.where(bad,(i+proposal)/2,proposal)
        proposal = np.where(active & (np.abs(residual(proposal)[0])>np.abs(f)),midpoint,proposal)
        i = np.where(active,proposal,i)
        used += active
    f,_,s,e = residual(i)
    state = np.column_stack((s,e,i,base[:,3]+gamma*i/w))
    error = np.max(np.abs(w[:,None]*(state-base)-rhs(state,beta,sigma,gamma)),axis=1)
    valid = (np.isfinite(state).all(axis=1) & (state.min(axis=1)>=0) &
             (np.abs(state.sum(axis=1)-1)<1e-13) & (error<2e-13))
    return state,used,error,valid


def advance(history, alpha, beta, sigma, gamma, step, integer=False):
    """Advance all draws, retaining aligned NaNs and failure metadata."""
    history,beta = np.asarray(history),np.asarray(beta)
    samples, count = beta.shape
    if history.shape[0]!=samples or history.shape[2]!=4:
        raise ValueError("Unexpected forecast dimensions")
    if (not np.isfinite(history).all() or np.min(history)<0 or
            np.max(np.abs(history.sum(axis=2)-1))>=1e-13 or not np.isfinite(beta).all()):
        raise ValueError("Invalid history or continuation")
    if integer:
        history = history[:,-1:].copy()
    prefix = history.shape[1]
    a = np.ones(samples) if integer else np.asarray(alpha)
    if np.any((a<=0)|(a>1)) or not np.isfinite(a).all():
        raise ValueError("Unsupported order")
    lag = None if integer else l1_kernel(a,prefix+count)
    weight = np.exp(-a*np.log(step)-gammaln(2-a))
    u = np.zeros((samples,prefix+count,4))
    u[:,:prefix] = history
    alive = np.ones(samples,dtype=bool)
    iterations = np.full((samples,count),-1,dtype=np.int16)
    failures = []
    for j in range(count):
        n = prefix+j
        ids = np.flatnonzero(alive)
        if not len(ids):
            break
        h = u[ids,:n]
        base = h[:,-1] if integer else history_base(h,lag[ids])
        states,it,err,ok = implicit_step(base,weight[ids],beta[ids,j],sigma,gamma)
        u[ids,n] = states
        iterations[ids,j] = it
        for k in np.flatnonzero(~ok):
            failures.append(dict(draw=int(ids[k]), time_after_cutoff=(j+1)*step,
                residual=float(err[k]) if np.isfinite(err[k]) else None, iterations=int(it[k]),
                min_state=float(states[k].min()) if np.isfinite(states[k]).all() else None))
        alive[ids[~ok]] = False
    result = u[:,prefix:]
    # Any draw with a failed step has no valid complete forecast distribution member.
    result[~alive] = np.nan
    return result, iterations, failures
