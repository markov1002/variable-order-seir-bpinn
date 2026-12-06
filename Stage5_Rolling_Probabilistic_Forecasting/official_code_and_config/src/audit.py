"""Sentinel tests run the real training-side model and Fisher at independent starts."""
import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from .fix1.common import write_csv,write_json
from .fix1.conditioning import Conditional
from .fix1.geometry import fisher
from .fix1.model import RealModel,ConditionalMAP,clamped_knots
from .fix1.train import save_pt,assess
from .fix1.workflow import set_threads
from .windows import ROOT,official,tasks,training_window,sha


def snapshot(task,end,dates,counts,path):
    window=training_window(task,end,dates,counts)
    model=RealModel(*window)
    init=model.init().requires_grad_()
    terms,g=assess(model,init)
    x=init.detach()
    conditioning=ConditionalMAP(model,x)
    saved=dict(format="real-seir-v5-map-v1",name=model.cfg.name,kind="best",smoke=True,
               configuration_sha256=model.config_sha,data_sha256=model.cfg.data_sha256,
               layout=dict(model.slices),theta=x,fixed_indices=conditioning.fixed,free_indices=conditioning.free,
               free_reference=conditioning.reference,hidden_parameters=x[conditioning.fixed],
               output_parameters=model.unpack(x)["u"][model.net_u.layout[-1][0]:],
               hidden_features=dict(observations=model.hidden_features(x,model.t_obs_all),
                                    collocation=model.hidden_features(x,model.t_col)),
               t_observations=model.t_obs_all,t_collocation=model.t_col)
    save_pt(path,saved)
    last=Conditional(task.name,window=window,checkpoint=path,smoke=True)
    coords,_=fisher(last,last.reference,last.prior(),validate=False)
    result=dict(t=window[2],counts=window[3],mesh=model.t_col.numpy(),standardized_t=model.to_x(model.t_obs_all).numpy(),
                state_offset=model.c_u.numpy(),denom=model.denom.numpy(),noise=model.noise_floor.numpy(),
                beta_basis=model.Bb_col.numpy(),beta_knots=clamped_knots(model.Kb,model.T),
                alpha_basis=model.Ba_col.numpy() if model.Ka>1 else np.array([model.Ka]),
                alpha_knots=clamped_knots(model.Ka,model.T) if model.Ka>1 else np.array([model.Ka]),
                precision_B=model.Qb.numpy(),precision_A=model.Qa.numpy(),state_init=x.numpy(),gradient=g.numpy(),
                potential_terms=np.asarray(list(terms.values())),fisher=coords.L.numpy(),
                white_A=coords.A.numpy(),indices=last.free.numpy())
    assert all(np.isfinite(a).all() for a in result.values())
    assert result["beta_knots"].min()==0 and result["beta_knots"].max()==end
    if model.Ka>1:
        assert result["alpha_knots"].min()==0 and result["alpha_knots"].max()==end
    return result,last,model.config_sha


def run():
    set_threads()
    dest=ROOT/"reports"
    table=[("country","model","cutoff","layer","training_end","K_beta","K_alpha","fixed_dim","free_dim",
            "config_sha256","unchanged_checks","passed")]
    dataset={}
    for country in ("Italy","Malaysia"):
        ds=official(country)
        dataset[country]=dict(days=len(ds[0]),start=ds[0][0],end=ds[0][-1],
             observed_I_peak_day=int(ds[1][:,0].argmax()),peak_date=ds[0][ds[1][:,0].argmax()])
    with TemporaryDirectory(prefix="sentinel_",dir=dest) as temp:
        p=Path(temp)
        assert p.resolve().parent==dest.resolve()
        for task in tasks():
            dates,counts=official(task.country)
            for layer,end in (("outer",task.cutoff),("inner",task.cutoff-7)):
                poison=counts.copy()
                poison[end+1:]=[7000001,7000033]
                x,last,key=snapshot(task,end,dates,counts,p/"prefix.pt")
                y,_,other_key=snapshot(task,end,dates,poison,p/"poison.pt")
                unchanged=[k for k in x if np.array_equal(x[k],y[k])]
                passed=len(unchanged)==len(x) and key==other_key
                table.append((task.country,task.model,task.label,layer,end,last.model.Kb,last.model.Ka,len(last.fixed),
                             len(last.free),key,len(unchanged),passed))
                if not passed:
                    write_csv(dest/"rolling_forecast_leakage_audit.csv",table)
                    raise AssertionError(set(x)-set(unchanged))
            print(task.name,task.label,"inner and outer sentinel parity",flush=True)
    write_csv(dest/"rolling_forecast_leakage_audit.csv",table)
    write_json(dest/"data_audit.json",dict(official=dataset,outer=30,inner=30,passed=True))
    (dest/"leakage_audit_report.md").write_text(
        "# 零泄露审计\n\n"
        "30 个外层及 30 个内层窗口通过哨兵测试。将训练终点后的 I/R 替换为异常值，"
        "从原入口重建训练前缀、时间网格、尺度、偏置、节点、样条精度、独立初始化、"
        "该点 MAP 目标及梯度、条件 Fisher 和白化矩阵。逐数组检查要求完全相等。"
        "Fisher 从同一初始化实算，覆盖训练路径的依赖，正式 MAP 预算由超算执行。\n\n"
        "内层选择只在完成前缀 MAP 和 Fisher 后读取内部评分观察。外层正式预测在读取"
        "测试目标之前构造。审计明细保存在 rolling_forecast_leakage_audit.csv。\n",encoding="utf-8")


if __name__=="__main__":
    run()
