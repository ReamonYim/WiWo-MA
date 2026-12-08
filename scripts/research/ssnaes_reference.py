"""Verify panel independence and disambiguate native specular multiplicity."""

import argparse
import importlib.util
import json
from pathlib import Path

import numpy as np

from dcn4_city import ROOT, digest, read, write_json
from ssnaes_domain import OUT, V4
from wiwo_ma.platform.polarized_paths import reconstruct_cfr


def archive_channels():
    cases = []
    for scope in (V4, V4.parent/"neural_wireless_environment_v3"):
        for row in read(scope/"plan.json")["groups"]:
            prefix = scope/"native"/f"lane-{row['lane']}"
            for actor in (0,1):
                start = prefix/f"{row['group']}-control-{actor}"
                for arm in ("micro","rotation","joint"):
                    path = prefix/f"{row['group']}-{arm}-{actor}"
                    yield start,path,cases


def panel(result):
    comparisons = []
    for a,b,_ in archive_channels():
        x,y = [read(p/"physical-state.json") for p in (a,b)]
        positions, orientation = ("tx_port_positions","tx_port_orientations_rad")
        fixed = (np.asarray(x[positions])==y[positions]).all(-1)&(np.asarray(x[orientation])==y[orientation]).all(-1)
        assert np.array_equal(x["rx_port_positions"],y["rx_port_positions"]) and x["actors"]==y["actors"]
        same = np.flatnonzero(fixed.reshape(16,4).all(-1))
        changed = np.flatnonzero(~fixed.reshape(16,4).all(-1))
        if not len(changed):
            continue
        first, second = [np.load(p/"channel.npz",allow_pickle=False)["H"].reshape(40,16,4,64) for p in (a,b)]
        e = (abs(first[:,same]-second[:,same])**2).sum()
        cases = (abs(first[:,same]-second[:,same])!=0)
        comparisons.append(dict(origin=str(a.relative_to(ROOT)), action=str(b.relative_to(ROOT)),
                                fixed_panels=same, independently_moved_panels=changed,
                                max_abs=abs(first[:,same]-second[:,same]).max(), num_elements_changed=int(cases.sum()),
                                error_energy=e, controlled_field_energy=(abs(first[:,same])**2).sum()))
    assert comparisons
    write_json(result, dict(comparisons=comparisons,n=len(comparisons),
                           unchanged_panel_comparisons=sum(len(a["fixed_panels"]) for a in comparisons),
                           max_abs=max(float(p["max_abs"]) for p in comparisons),
                           structurally="NativeRT rebuilds separate 4-source panel chunks. Panel/arm geometry and RF coupling are absent. Mechanical collisions and joint communication evaluation remain coupled."))


def inspect(result):
    primary = V4.parent/"neural_wireless_environment_v3"/"native/lane-3/cert-15-control-1"
    extra = V4/"probe-200k/cert-15/control"
    reports = {}
    for frequency, location in ((100_000,primary),(200_000,extra)):
        p = location/"paths-00056.npz"
        receipt = read(location/"receipt.json")
        assert digest(p)==receipt["paths"][p.name]["sha256"]
        configuration = read(location/"native-config.json")
        with np.load(p,allow_pickle=False) as a, np.load(location/"channel.npz",allow_pickle=False) as native:
            raw = reconstruct_cfr([a],configuration)
            # Full CFR belongs to separate source indexes, never add two
            # chunks for a port.
            other = native["H"][:,:,56:60]
            contribution = raw[:,:,56:60]
            archive_cfr_nmse = float((abs(contribution-other)**2).sum()/(abs(other)**2).sum())
            names = json.loads(str(a["object_map_json"]))
            car=[int(i) for i,n in names.items() if n=="nwt_vehicle_MI_NissanBodyWork2"]
            chosen=np.isin(a["object_ids"][:,0],car)
            chosen &= ((a["interaction_types"]>0).sum(-1)==1)&(a["primitive_ids"][:,0]==4156)&(a["user"]==1)
            values=[]
            for t in (57,59):
                mask=chosen&(a["tx_port"]==t)
                c=np.asarray(a["coefficient"])[mask]
                pts=np.asarray(a["vertices"])[mask,0]
                delay=np.asarray(a["delay_s"])[mask]
                values.append(dict(tx=t,count=len(c),distinct_vertices=len(np.unique(pts,axis=0)),
                                   path_count=len(set(zip(map(tuple,pts),delay,c))), coherent_magnitude=abs(c.sum()),
                                   typical_record_magnitude=np.median(abs(c)), point_diameter_m=np.linalg.norm(pts-pts[0],axis=-1).max(),
                                   delay_span_m=(delay.max()-delay.min())*299792458.,
                                   coherent_phase_rad=np.angle(c.sum())))
        reports[str(frequency)] = dict(records=values, per_chunk_export_vs_SDK_CFR=archive_cfr_nmse)
    sdk=Path(importlib.util.find_spec("sionna").submodule_search_locations[0])/"rt/path_solvers"
    files=("path_solver.py","sb_candidate_generator.py","image_method.py","paths.py")
    write_json(result, dict(raw=reports,sdk_source={f:digest(sdk/f) for f in files},
        qualitative="Candidate generator uses quantized plane hash before image-method refinement; near-same vertices within one source chunk survive into the SDK's CFR. Their upstream exact hash divergence is unverified.",
        cutoff="No record dropped. Raw fixed 100K source for learning; independently certified field remains a separate comparison, disputed support stays unresolved."))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("command",choices=("panel","multiplicity"))
    p.add_argument("--out",type=Path,default=OUT)
    a=p.parse_args()
    fn=panel if a.command=="panel" else inspect
    fn(a.out/f"{a.command}-audit.json")
