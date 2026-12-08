"""Summarize mechanical closure, budget attribution and event witnesses."""

import argparse
from pathlib import Path

import numpy as np

from dcn4_city import digest, read, write_json
from dcn2_mechanics import packet_rows
from dcn_data import Planes
from ssnaes_pack import init_book
from ssnaes_v2_certify import energy
from ssnaes_v2_data import OUT, locations
from pnwo_dynamic_corpus import PROBE_PORT


def study(out):
    gate=read(out/"certification-gate.json")
    plan=read(out/"plan.json")
    result=out/"reference-diagnostics.json"
    if result.exists():
        return
    records={}
    location=out/"packets"
    location.mkdir(exist_ok=True)
    for row in plan["trajectories"]:
        key=row["id"]
        f=out/"certified"/f"{key}.json"
        meta=read(f)
        assert digest(f)==gate["certified_receipts"][key]["json_sha256"]
        exact=read(out/"plans"/f"{key}.json")["frames"]
        packet=location/f"{key}.npy"
        temp=packet.with_name(f".{packet.name}")
        positions=packet_rows([f["physical"] for f in exact])
        with temp.open("wb") as stream:
            np.save(stream,positions,allow_pickle=False)
        temp.replace(packet)
        seed=locations(out,key)["000-100000"]
        with np.load(seed/"channel.npz",allow_pickle=False) as raw:
            anchor=location/f"{key}-anchor.npz"
            temporary=anchor.with_name(f".{anchor.name}")
            with temporary.open("wb") as stream:
                np.savez_compressed(stream,H0=raw["H"][:,0],initial_packet=positions[:1],
                    **init_book(seed,Planes(read(seed/"native-config.json"))))
            temporary.replace(anchor)
        write_json(packet.with_suffix(".json"),dict(plan_sha256=row["sha256"],sha256=digest(packet),
                                                   anchor_sha256=digest(anchor)))
        with np.load(f.with_suffix(".npz"),allow_pickle=False) as q:
            raw,c,parts,eligible=(q[k] for k in ("raw100","certified","raw_components","certified_coverage"))
            unknown=q["terms100"][:,2]
            pure=q["terms100"][:,0]
            births=q["delta_cert_components"]
        physical=c.sum(1)
        difference=np.diff(raw,axis=0)-np.diff(physical,axis=0)
        m=np.diff(pure,axis=0)
        un=np.diff(unknown,axis=0)
        error=energy(difference)
        scale=energy(np.diff(raw,axis=0))
        records[key]=dict(
            native_delta_energy=scale,certified_delta_energy=energy(np.diff(physical,axis=0)),
            raw_certified_delta_error_energy=error,extra_record_delta_energy=energy(m),
            extra_record_vs_total_error_energy=energy(m)/max(error,1e-30),
            extra_record_error_cross=2.*float((m.conj()*(difference-m)).real.sum()),
            unresolved_delta_energy=energy(un),
            extra_record_diagnostic_error_reduction=(error-energy(difference-m))/max(error,1e-30),
            count_uncertainty=meta["budget_transitions"],
            witness=[],newborn_coherent_global_energy=energy(births[:,1]),
            disappearing_coherent_global_energy=energy(births[:,2]),
            unaltered_sdk_reference=True,
        )
        if row["kind"]=="micro":
            for j,t in enumerate(exact):
                if not t["role"].startswith("translation-lambda-"):
                    continue
                r=raw[j]-raw[0]
                d=physical[j]-physical[0]
                ids=((1,57),(1,59),(1,40))
                witnesses=[dict(ue=u,tx=tx,actor_cert_amplitude=abs(c[j,3,u,tx,32]),
                    actor_cert_phase_delta_rad=np.angle(c[j,3,u,tx,32]*c[0,3,u,tx,32].conj()),
                    actor_raw_amplitude=abs(parts[j,3,u,tx,32])) for u,tx in ids]
                records[key]["witness"].append(dict(role=t["role"],shift_m=t["max_tx_shift_m"],raw_energy=energy(r),
                    certified_energy=energy(d),cross_reference_NMSE=energy(r-d)/max(energy(d),1e-30),links=witnesses))
        else:
            for j,t in enumerate(exact):
                cen=32
                wave=c[j,3,1,PROBE_PORT,cen]
                observed=parts[j,3,1,PROBE_PORT,cen]
                records[key]["witness"].append(dict(tick=t["tick"],role=t["role"],
                   certified_LOS=bool(eligible[j,0,0,PROBE_PORT]),raw_LOS=bool(abs(parts[j,0,0,PROBE_PORT,cen])>0),
                   certified_actor_amplitude=abs(wave),certified_actor_phase_rad=np.angle(wave) if wave else None,
                   raw_actor_amplitude=abs(observed),raw_actor_phase_rad=np.angle(observed) if observed else None,
                   certified_actor_mode_count=int(meta["frames"][j]["component_modes"][3])))
    write_json(result,dict(groups=records,terms="Extra matched native records are a coherent sensitivity term, including interference cross terms. No raw records rewritten.",
                witness_TX=PROBE_PORT,coverage="Static and dynamic certified candidate subfield, all raw comparison separately."))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,default=OUT)
    study(p.parse_args().out)
