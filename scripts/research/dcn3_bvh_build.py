"""Compile the existing local Actor triangle tree to a stackless CUDA asset."""

import argparse
from pathlib import Path

import numpy as np

from dcn3_capture import OUT
from pnwo_dynamic_corpus import ASSETS
from wiwo_ma.neural_sim.geometry import Visibility
from wiwo_ma.neural_sim_v2.town import Vehicle
from wiwo_ma.neural_sim_v3.native import digest,write_json


def compile_actor(out,leaf=8):
    if out.exists():
        raise FileExistsError(out)
    car=Vehicle(ASSETS/"vehicle-receipt.json")
    triangles=np.concatenate([v[f] for v,f,_ in car.parts])
    tree=Visibility(triangles,leaf_size=leaf)
    nodes=[]
    metadata=[]
    faces=[]
    for j,(lo,hi,ids,children) in enumerate(tree.nodes):
        nodes.append(np.r_[lo,hi])
        metadata.append([j+1,0,len(faces),len(ids) if ids is not None else 0])
        if ids is not None:
            faces.extend(triangles[ids])
        else:
            assert children[0]==j+1
    def skip(j):
        child=tree.nodes[j][3]
        end=skip(child[-1]) if len(child) else j+1
        if len(child):
            assert skip(child[0])==child[-1]
        metadata[j][1]=end
        return end
    assert skip(0)==len(nodes)
    v=np.asarray(faces)
    co=np.concatenate([v[:,0],v[:,1]-v[:,0],v[:,2]-v[:,0]],axis=1)
    np.savez(out,bounds=np.asarray(nodes),node=np.asarray(metadata,np.int32),
             edges=co,leaf=np.array(leaf))
    write_json(out.with_suffix(".json"),dict(asset_sha256=digest(out),vehicle_sha256=digest(ASSETS/"vehicle.npz"),
                triangles=len(v),bvh_nodes=len(nodes),leaf=leaf,open_segment_epsilon_m=2e-5))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,default=OUT/"actor-bvh.npz")
    compile_actor(p.parse_args().out)
