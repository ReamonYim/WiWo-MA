"""Run recovered Full64 operators with frozen assets and actual legal mechanics."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from dcn3_runtime import Resident
from dcn4_city import V3, write_json
from dcn_env import communication
from ssnaes_bench import choose, plant
from ssnaes_domain import STEP
from ssnaes_runtime import ResidentEvolution
from ssnaes_v2_mechanics import TransactionWorld
from ssnaes_v2_runtime import ResidentV2
from ssnaes_v3_common import OUT,V1,V2
from ssnaes_v3_runtime import ResidentV3


def validate(h):
    assert h.shape==(1,40,64,64) and np.iscomplexobj(h) and np.isfinite(h).all()


def run(args):
    folder=args.out.resolve()
    folder.mkdir(parents=True,exist_ok=True)
    scene,cfg,_,snap,spec=plant(V1)
    world=TransactionWorld(cfg,scene.vehicle)
    world.restore(snap)
    packets=[]
    poses=[]
    for _ in range(args.steps):
        packet=world.apply(choose(world,spec,0),(world.tick+1)*STEP,packet=True)
        packets.append(packet)
        poses.append(hashlib.sha256(packet.tobytes()).hexdigest())
    packets=np.stack(packets)
    outputs={}
    observed={}
    inputs=packets[:1]
    operators={
        "DC-NWFS-V3":lambda:Resident(V3/"dataset",V3/"model-mesh/frozen.pt",mesh=V3/"actor-bvh.npz"),
        "SS-NAES-V1":lambda:ResidentEvolution(V1,episode="episode-15",method="hybrid"),
        "SS-NAES-V2":lambda:ResidentV2(V2,method="mode-certified-4"),
        "SS-NAES-V3":lambda:ResidentV3(OUT),
        "SS-NAES-V3-coefficient":lambda:ResidentV3(OUT,method="coefficient-32-certified-4"),
    }
    for name,create in operators.items():
        with create() as op:
            if name=="SS-NAES-V1":
                op.reset(1)
            if name=="SS-NAES-V3":
                fields=[]
                for packet in packets:
                    h=op.query(packet[None],full=True)
                    validate(h)
                    fields.append(h[0])
                h=np.stack(fields)
                op.clone_state()
                a=op.query(packets[-1:],full=True)
                op.restore_state()
                b=op.query(packets[-1:],full=True)
                np.testing.assert_array_equal(a,b)
            else:
                h=op.query(inputs,full=True)
                validate(h)
            outputs[name]=h
            observed[name]=dict(shape=list(h.shape),reward=communication(h).tolist(),
                real_power=float(np.sum(abs(h)**2,dtype=np.float64)),online_native_RT=0)
    if args.reference:
        old=np.load(args.reference,allow_pickle=False)
        np.testing.assert_array_equal(old["packets"],packets)
        for key,h in outputs.items():
            before=old[key]
            error=h-before
            maximum=float(abs(error).max())
            assert maximum<=2.e-9, (key,maximum)
            observed[key].update(max_complex_absolute_difference=maximum,
                CSI_NMSE=float(np.sum(abs(error)**2,dtype=np.float64)/np.sum(abs(before)**2,dtype=np.float64)),
                reward_max_difference=float(abs(communication(h)-communication(before)).max()))
    np.savez_compressed(folder/"channels.npz",packets=packets,**outputs)
    write_json(folder/"smoke.json",dict(steps=args.steps,physical_step_s=STEP,physical_packet_hashes=poses,
        vehicle_updated=bool(np.any(packets[0,624:627]!=packets[-1,624:627])),
        online_native_RT=0,models=observed,branch_same_packet=True,full_csi_queries=args.steps,
        historical_target_CSI_inputs=0,reset_anchor="V1 original episode-15 anchor only"))
    print(folder/"smoke.json")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--steps",type=int,default=100)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--reference",type=Path)
    a=p.parse_args()
    if a.steps<1:
        p.error("--steps must be positive")
    run(a)
