"""Create new chain-aligned frozen-system Rt products from qualified EqWeight fits."""
import numpy as np

from .fix1.common import ROOT, NAMES, load, write_csv
from .fix1.geometry import arrays
from .windows import read


def export(base):
    for name in NAMES:
        folder=base/name
        marker=read(folder/"completed.json")
        if marker["status"]!="PASS":
            continue
        cfg=load(name)[0]
        tier=folder/f"tier{marker['accepted_tier']}"
        with np.load(tier/"joint_posterior.npz",allow_pickle=False) as z:
            alpha,beta,s,time=z["alpha"],z["beta"],z["state"][...,0],z["time"]
            rt=beta*s/cfg.gamma
            crossing=(rt[...,:-1]>=1)&(rt[...,1:]<1)
            has=crossing.any(axis=-1)
            k=crossing.argmax(axis=-1)
            lo=np.take_along_axis(rt,k[...,None],axis=-1)[...,0]
            hi=np.take_along_axis(rt,(k+1)[...,None],axis=-1)[...,0]
            crossed=np.full(has.shape,np.nan)
            crossed[has]=time[k[has]]+(time[k[has]+1]-time[k[has]])*(1-lo[has])/(hi[has]-lo[has])
            arrays(base/"stage4_interface"/f"{name}.npz",alpha=alpha,beta=beta,s=s,Rt=rt,time=time,
                   first_downcrossing_day=crossed,has_downcrossing=has,gamma=cfg.gamma,sigma=cfg.sigma,
                   theta=z["theta"], state=z["state"],dates=z["dates"])
            flat=rt.reshape(-1,len(time))
            low,mid,high=np.quantile(flat,[.025,.5,.975],axis=0)
            write_csv(base/"stage4_interface"/f"{name}_Rt.csv",
                      [("day","mean","median","q025","q975","prob_below_1"),
                       *zip(time,flat.mean(axis=0),mid,low,high,(flat<1).mean(axis=0))])


if __name__=="__main__":
    export(ROOT/"results")

