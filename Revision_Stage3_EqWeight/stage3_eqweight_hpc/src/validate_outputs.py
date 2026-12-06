from pathlib import Path
import sys, shutil, json
from types import SimpleNamespace
from itertools import combinations

from src.run_full import chains
from src.aggregate_full import aggregate
from src.stage4_interface import export
from src.fix1.common import NAMES, write_json

def main():
    builder=Path(sys.argv[1]).resolve()
    smoke=builder/'verified_smoke'
    src=smoke/'Malaysia_M2'
    out=builder/'post_fixture'
    out.mkdir(exist_ok=True)
    # Reopen four independently isolated chain processes with complete artifacts.
    assert len(chains("Malaysia_M2",src,0,True,False))==4
    # Exercise IO with a single smoke model. PASS is a marker only in this isolated fixture.
    folder=out/'Malaysia_M2'
    shutil.copytree(src,folder,dirs_exist_ok=True,ignore=shutil.ignore_patterns('chains','*.pt','*.npz'))
    for i in (0,1):
        shutil.copyfile(src/f'tier{i}/joint_posterior.npz',folder/f'tier{i}/joint_posterior.npz')
    write_json(folder/'completed.json',dict(status='PASS',accepted_tier=0,fixture=True))
    aggregate(out,allow_partial=True)
    assert (out/'summary'/'within_eqweight_ic.csv').is_file()
    for name in NAMES:
        if name!='Malaysia_M2':
            write_json(out/name/'completed.json',dict(status='FAILED_DIAGNOSTICS',fixture=True))
    export(out)
    assert (out/'stage4_interface/Malaysia_M2.npz').is_file()
    write_json(builder/'validation'/'output_fixture.json',dict(
        scope="Malaysia_M2 short-chain I/O fixture", parallel_spawn_reopened_validated_chains=4,
        aggregate=True, stage4_interface=True, prepared_from_verified_smoke=True))
    print('Parallel resume and output fixture finished.')

if __name__=='__main__':
    main()

