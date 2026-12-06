"""Persistence, damped additive ETS and a small direct multi-horizon MLP."""
import argparse

import numpy as np
from scipy.optimize import minimize
import torch

from .fix1.geometry import arrays
from .windows import RESULTS,official,tasks

METHODS=("Persistence","ETS","MLP")


def ets(train,horizon):
    # Additive error and damped additive trend on log1p counts.
    def per_channel(y):
        x=np.log1p(y)
        def fit(p):
            a,b,d=p
            level=x[0]
            trend=x[1]-x[0]
            loss=0.
            for obs in x[1:]:
                one=level+d*trend
                err=obs-one
                loss+=err**2
                old=level
                level=one+a*err
                trend=(1-b)*d*trend+b*(level-old)
            return loss,level,trend
        sol=minimize(lambda p:fit(p)[0],[.5,.2,.97],bounds=[(.01,.99),(.0,.99),(.8,.999)],
                     method="L-BFGS-B")
        _,l,t=fit(sol.x)
        return np.expm1(l+t*np.cumsum(sol.x[-1]**np.arange(1,horizon+1)))
    return np.column_stack([per_channel(col) for col in train.T])


def mlp(train,seed):
    h,lookback=14,7
    original=np.log1p(train)

    def fit(x,epochs,validation=None):
        scale=np.maximum(x.std(axis=0),.05)
        center=x.mean(axis=0)
        standardized=(x-center)/scale
        xtrain=torch.tensor(np.stack([standardized[i-lookback:i].ravel() for i in range(lookback,len(x)-h+1)]))
        ytrain=torch.tensor(np.stack([standardized[i:i+h].ravel() for i in range(lookback,len(x)-h+1)]))
        torch.manual_seed(seed)
        network=torch.nn.Sequential(torch.nn.Linear(14,12),torch.nn.Tanh(),torch.nn.Linear(12,28)).double()
        opt=torch.optim.Adam(network.parameters(),lr=.018,weight_decay=.01)
        query=torch.tensor(standardized[-lookback:].ravel()).unsqueeze(0)
        best=(float("inf"),1)
        for step in range(1,epochs+1):
            opt.zero_grad()
            (network(xtrain)-ytrain).square().mean().backward()
            opt.step()
            if validation is not None:
                with torch.no_grad():
                    error=float((network(query).reshape(h,2)-torch.tensor((validation-center)/scale)).square().mean())
                if error < best[0]:
                    best=error,step
        return best[1] if validation is not None else np.expm1(network(query).detach().numpy().reshape(h,2)*scale+center)

    if len(train)<lookback+2*h+1:
        raise ValueError("Training history is too short for disjoint 14-day temporal validation")
    chosen=fit(original[:-h],60,original[-h:])
    return fit(original,chosen)


def point(method,train,seed):
    if method=="Persistence":
        return np.repeat(train[-1:],14,axis=0)
    if method=="ETS":
        return ets(train,14)
    if method=="MLP":
        return mlp(train,seed)
    raise ValueError(method)


def baselines(train,seed):
    payload={}
    for method in METHODS:
        mean=point(method,train,seed)
        payload[f"{method}_point"]=mean
        for horizon in (7,14):
            first=36 if method=="MLP" else 18
            endpoints=range(max(first,len(train)-horizon-11),len(train)-horizon+1)
            residuals=np.asarray([train[n:n+horizon]-point(method,train[:n],seed+n)[:horizon] for n in endpoints])
            payload[f"{method}_{horizon}_origins"]=len(residuals)
            if len(residuals)>=8:
                payload[f"{method}_{horizon}_samples"]=mean[:horizon]+residuals
    return payload


def main():
    from pathlib import Path
    p=argparse.ArgumentParser()
    p.add_argument("--country",choices=("Italy","Malaysia"))
    p.add_argument("--origin",type=int,choices=range(1,6))
    p.add_argument("--results-dir",type=Path,default=None)
    args=p.parse_args()
    results_root=args.results_dir.resolve() if args.results_dir else RESULTS
    torch.set_num_threads(1)
    for task in tasks():
        if task.model!="M0" or (args.country and task.country!=args.country) or (args.origin and task.origin!=args.origin):
            continue
        date,counts=official(task.country)
        output=results_root/"baselines"/task.country/task.label/"baseline.npz"
        result=baselines(counts[:task.cutoff+1].copy(),task.rng_seed)
        arrays(output,**result)


if __name__=="__main__":
    main()
