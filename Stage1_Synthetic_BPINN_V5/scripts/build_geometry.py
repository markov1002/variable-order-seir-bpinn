"""Build the frozen group manifests without training or sampling."""
import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch

import v5_core as core
from spline_frac_seir_bpinn_v5 import ROOT, GROUPS, load_group, plan_for, read_json, v4


def main():
    pilot = read_json(ROOT / "references/pilot/pilot.json")
    model, data, maps, scores = v4.load_inputs(SimpleNamespace(inputs=ROOT / "inputs"))
    current = vars(model.cfg)["model_config"]
    if current != pilot["model"]:
        raise ValueError("Model differs from V5 pilot")
    if any(v4.file_sha(ROOT / "inputs" / name) != sha for name,sha in pilot["input_sha256"].items()):
        raise ValueError("Input differs from V5 pilot")
    seed0 = ROOT / "preconditioner/seed0_geometry.npz"
    if v4.file_sha(seed0) != pilot["geometry_sha256"]:
        raise ValueError("Seed0 geometry is not a byte-for-byte pilot copy")
    if pilot["sampling"] != core.PLAN:
        raise ValueError("Sampler settings differ from pilot")
    seed1 = ROOT / "preconditioner/seed1_geometry.npz"
    for seed, code, source in ((0,"A",seed0),(1,"B",seed1)):
        last = core.LastLayer(model, maps[seed])
        if seed == 1:
            rep, check = core.make_geometry(last, source)
        else:
            with np.load(source, allow_pickle=False) as arc:
                rep = v4.GNCoordinates(*(torch.from_numpy(arc[k]) for k in ("B","L","theta_map")))
                core.check_close(rep.reference, last.reference, 0., 0.)
                core.check_close(rep.A, torch.from_numpy(arc["A"]), 0., 0.)
            check = {"geometry_byte_identical_to_pilot": True, "damping": 0}
        verification = core.verify_conditioning(last, rep)
        name = GROUPS[code]
        map_sha = v4.file_sha(ROOT / "inputs" / f"map_seed{seed}.npz")
        frozen = dict(experiment=name, sampling=dict(core.PLAN, samples=2000 if code=="A" else 500, hidden_map_seed=seed),
                      model=current, data_sha256=v4.data_sha(data), map_sha256=map_sha,
                      geometry_path=source.relative_to(ROOT).as_posix(), geometry_sha256=v4.file_sha(source),
                      feature_sha256=last.feature_sha, v4_core_sha256=v4.file_sha(ROOT/"inputs/spline_frac_seir_bpinn_v4.py"),
                      v5_core_sha256=v4.file_sha(ROOT/"v5_core.py"), v4_map_objective=scores[seed])
        v4.atomic_json(ROOT / "configs" / f"{name}.json", frozen)
        v4.atomic_json(ROOT / "validation" / f"seed{seed}_hpc_validation.json", dict(passed=True, **check, **verification))
        load_group(plan_for(code))
        print(f"{name} frozen geometry: {frozen['geometry_sha256']}", flush=True)
    a,b = (plan_for(key).config for key in GROUPS)
    for key in ("feature_sha256","geometry_sha256","map_sha256"):
        if a[key] == b[key]:
            raise ValueError(f"Expected distinct reference identity: {key}")
    with np.load(seed0,allow_pickle=False) as x, np.load(seed1,allow_pickle=False) as y:
        np.testing.assert_array_equal(x["B"],y["B"])
        np.testing.assert_array_equal(x["Q"],y["Q"])
        np.testing.assert_array_equal(x["t_col"],y["t_col"])
        if np.array_equal(x["J"],y["J"]) or np.array_equal(x["L"],y["L"]):
            raise ValueError("Seed1 derivative geometry was not constructed independently")
    v4.atomic_json(ROOT / "validation/group_isolation.json", dict(passed=True, identical_likelihood_and_prior=True,
                   distinct_feature_geometry_and_map=True, seed0_exact_pilot_reuse=True, seed1_jacobian_recomputed=True,
                   separate_sampling_and_results=True))


if __name__ == "__main__":
    main()
