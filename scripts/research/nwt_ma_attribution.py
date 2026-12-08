"""Ordered physical attribution of native MA changes using only anchor geometry."""
import argparse
import json
from pathlib import Path
import numpy as np
from scipy.constants import c

from nwt_transport_study import SceneSupport, Transport, basis_fields, frame
from wiwo_ma.neural_sim.geometry import image_path
from wiwo_ma.neural_sim.wave import field, reflect, rotations, slab, unit
from wiwo_ma.neural_sim_v3.protocol import ma_actions


def interacted(model,state,ports,direction,anchor_dir,faces,stage):
    radio=model.radio
    rx=np.asarray(state["rx_port_map"])
    user,r,t=np.asarray(ports).T
    ri=np.r_[0,np.cumsum(np.bincount(rx[:,0])[:-1])][user]+r
    waves={}
    for side,ids,angle in (("tx",t,direction[0]),("rx",ri,-direction[-1])):
        key=side+"_port_orientations_rad"
        old=rotations(np.asarray(model.state[key])[ids])
        new=rotations(np.asarray(state[key])[ids])
        args=(radio[side+"_pattern"],radio[side+"_polarization"],np.asarray(state[side+"_port_map"])[ids,-1])
        hold=field(*args,old,np.broadcast_to(angle,(len(ids),3)))
        move=field(*args,new,np.broadcast_to(angle,(len(ids),3)))
        if stage=="direction":
            waves[side]=hold
        elif stage=="pattern":
            ratio=np.linalg.norm(move,axis=-1)/np.maximum(np.linalg.norm(hold,axis=-1),1e-20)
            waves[side]=hold*ratio[:,None]
        else:
            waves[side]=move
    e=waves["tx"]
    for i,face in enumerate(faces):
        if stage=="material":
            e=reflect(e,direction[i],direction[i+1],face.normal,face.material,model.carrier)
            continue
        te,tm=slab(abs(anchor_dir[i]@face.normal),*face.material[:3],model.carrier)
        te_axis=np.cross(direction[i],face.normal)
        if np.linalg.norm(te_axis)<1e-9:
            te_axis=np.cross(direction[i],np.eye(3)[np.argmin(abs(direction[i]))])
        te_axis=unit(te_axis)
        mi,mo=np.cross(direction[i],te_axis),np.cross(direction[i+1],te_axis)
        e=(te*(e@te_axis)[:,None]*te_axis+tm*(e@mi)[:,None]*mo)*np.sqrt(1-face.material[3]**2)
    return np.sum(e*waves["rx"],axis=-1)


def analyze(folder):
    control=frame(folder/"control")
    model=Transport(SceneSupport(control[0]),control)
    assert not model.unsupported
    names=("length_phase","spreading","direction","pattern","polarization","material")
    report={}
    baseline=None
    for tag in ma_actions(control[0]):
        _,state,h,_,_,_=frame(folder/tag)
        stages={name:np.zeros_like(h,dtype=np.complex128) for name in names}
        for ray,ports,old,delay,_,faces in model.rays:
            tx,rx=model.ends(state,ray.word[0])
            chain,valid=image_path(tx[None,:],rx[None,:],faces)
            if not valid[0]:
                continue
            points=np.concatenate(chain,axis=0)
            steps=np.diff(points,axis=0)
            length=np.linalg.norm(steps,axis=1).sum()
            shift=(length-ray.length)/c
            alpha=np.exp(-2j*np.pi*model.carrier*shift)
            spread=ray.length/length
            directions=unit(steps)
            original=unit(np.diff(ray.points,axis=0))
            reference=basis_fields(model.state,ports,model.radio,original,faces)
            scale=np.vdot(reference,old)/max(np.sum(abs(reference)**2),1e-30)
            values=[old,old*spread]
            for mode in names[2:]:
                value=interacted(model,state,ports,directions,original,faces,mode)
                values.append((old+scale*(value-reference))*spread)
            for key,gain in zip(stages,values):
                stages[key][tuple(np.asarray(ports).T)] += model.waves(delay+shift,gain*alpha)
        if tag=="control":
            baseline=stages
        true=h-control[2]
        denom=float(np.sum(abs(true)**2))
        previous=np.zeros_like(h)
        report[tag]={}
        for key,pred in stages.items():
            delta=pred-baseline[key]
            error=float(np.sum(abs(true-delta)**2))
            report[tag][key]=dict(added_delta_energy=float(np.sum(abs(delta-previous)**2)),
                                  remaining_delta_nmse=error/denom if denom>1e-22 else None)
            previous=delta
    return dict(scope="Ordered, nonorthogonal changes, model sees anchor rays only.",actions=report)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder",type=Path)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    with a.out.open("x") as f:
        json.dump(analyze(a.folder),f,indent=2,allow_nan=False)
        f.write("\n")
