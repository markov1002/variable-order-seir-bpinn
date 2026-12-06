"""Native quantile WIS and empirical CRPS in people."""
import numpy as np

LEVELS = (.50,.80,.90,.95)
PROBS = np.sort(np.r_[.5, (1-np.array(LEVELS))/2,(1+np.array(LEVELS))/2])


def quantiles(samples):
    return np.quantile(samples,PROBS,axis=0)


def wis(samples, observed):
    if not np.isfinite(samples).all():
        raise ValueError("WIS needs valid ensemble draws")
    alphas = 1-np.asarray(LEVELS)
    lo,hi = np.quantile(samples,alphas/2,axis=0),np.quantile(samples,1-alphas/2,axis=0)
    target = np.asarray(observed)
    weights = alphas.reshape((-1,)+(1,)*target.ndim)/2
    miss = np.maximum(lo-target,0)+np.maximum(target-hi,0)
    return (.5*np.abs(np.median(samples,axis=0)-target) +
            (weights*(hi-lo)+miss).sum(axis=0))/(len(alphas)+.5)


def crps(samples, observed):
    if not np.isfinite(samples).all():
        raise ValueError("CRPS needs valid ensemble draws")
    ordered = np.sort(samples,axis=0)
    n = len(ordered)
    weights = (2*np.arange(n)+1-n).reshape((-1,)+(1,)*(ordered.ndim-1))
    return np.mean(np.abs(ordered-observed),axis=0) - np.sum(weights*ordered,axis=0)/n**2


def score(point, observed, samples=None):
    error = point-observed
    result = dict(RMSE=float(np.sqrt((error**2).mean())), MAE=float(np.abs(error).mean()),
                  PICP95=None,MPIW95=None,CRPS=None,WIS=None)
    if samples is not None:
        lo,hi = np.quantile(samples,[.025,.975],axis=0)
        result.update(PICP95=float(np.mean((lo<=observed)&(observed<=hi))),
                      MPIW95=float(np.mean(hi-lo)),CRPS=float(crps(samples,observed).mean()),
                      WIS=float(wis(samples,observed).mean()))
    return result
