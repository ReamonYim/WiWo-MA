"""Independent mixed-order discovery and coherent dynamic event accounting."""

import argparse
from collections import Counter
import fcntl
from pathlib import Path
from time import perf_counter

import numpy as np

from dcn4_city import digest, read, write_json
from dcn_data import Planes
from pnwo_dynamic_dataset import DEFAULT_HIT
from pnwo_high_order import FirstHit, Mesh
from pnwo_identity_study import reconstruct
from ssnaes_v2_certify import GROUPS, TERMS, component, energy, one, powers
from ssnaes_v3_common import OUT
from wiwo_ma.neural_sim.wave import rotations
from wiwo_ma.platform.config import frequency_offsets

C=299792458.
CHANGES=("persistent", "actor_birth", "actor_death", "los_restored", "los_blocked",
         "static_reflection_restored", "static_reflection_blocked", "other_static_change",
         "higher_birth", "higher_death")


def save(path,**arrays):
    tmp=path.with_name(f".{path.name}")
    with tmp.open("wb") as f:
        np.savez_compressed(f,**arrays)
    tmp.replace(path)


def paths(out,row):
    file=out/"plans"/f"{row['id']}.json"
    assert digest(file)==row["sha256"]
    return read(file)


def synthesize(g,length,f):
    return g[...,None]*np.exp(-2j*np.pi/C*length[...,None]*f)


def jones(field,carrier):
    mode=field["source"].astype(np.complex128)
    for i in range(field["reflection"].shape[1]):
        if i:
            mode=(field["transport"][:,i-1] @ mode[...,None])[...,0]
        mode=mode*field["reflection"][:,i]
    return (field["receiver"]*mode).sum(-1)*C/(4*np.pi*carrier*field["length"])


def independent_higher(out,row):
    """Union geometry-only mixed-order discovery over the event endpoints and center."""
    home=out/"higher"/row["id"]
    home.mkdir(parents=True,exist_ok=True)
    trail=paths(out,row)
    cfg=trail["config"]
    anchors=sorted({0,len(trail["frames"])//2,len(trail["frames"])-1})
    specification=home/"probe.json"
    final=home/"completed.json"
    if final.exists():
        receipt=read(final)
        assert receipt["plan_sha256"]==row["sha256"]
        expected={"probe.json"}|{f"{i:03d}{suffix}" for i in range(len(trail["frames"]))
                                  for suffix in (".npz",".json")}
        files=receipt["artifacts"]
        assert expected<=files.keys()
        for name in expected:
            sha=files[name]
            assert digest(home/name)==sha
        if expected!=files.keys():
            # An interrupted resume could index a previous copy of its own receipt.
            # Preserve it and reseal only the already verified physical inputs.
            audit=out/"logs"/f"{row['id']}-higher-index-repair.json"
            assert not audit.exists()
            write_json(audit,receipt)
            receipt["artifacts"]={name:files[name] for name in sorted(expected)}
            write_json(final,receipt)
        return
    watch=perf_counter()
    mesh=Mesh(cfg,FirstHit(DEFAULT_HIT),"full64")
    if specification.exists():
        previous=read(specification)
        assert previous["plan_sha256"]==row["sha256"]
        union=[{tuple(s) for s in q} for q in previous["triangle_chains"]]
    else:
        union=[set() for _ in range(40)]
        base=np.asarray(cfg["base_stations"][0]["position_m"])
        for index in anchors:
            state=trail["frames"][index]["physical"]
            scene=mesh.scene(state)
            rx=np.asarray(state["rx_port_positions"],float)
            routes=[set() for _ in rx]
            scene.discover_actor(base,rx,1.25,256,routes)
            for collection,candidates in zip(union,routes,strict=True):
                for seq in candidates:
                    primitive=tuple(int(scene.planes[x][2]) for x in seq)
                    sides=[x>=mesh.static_count for x in primitive]
                    if len(primitive) in (2,3) and any(sides):
                        collection.add(primitive)
        write_json(specification,dict(plan_sha256=row["sha256"],anchor_indices=anchors,
                   radius_hint_m=1.25,actor_surface_aims=256,triangle_chains=[sorted(x) for x in union],
                   proposal_seconds=perf_counter()-watch,
                   scope="Independent geometry-only discovery of mixed and Actor-only chains. This samples the discovery space."))
    for index,step in enumerate(trail["frames"]):
        dest=home/f"{index:03d}.npz"
        receipt=dest.with_suffix(".json")
        if receipt.exists():
            assert read(receipt)["sha256"]==digest(dest)
            continue
        state=step["physical"]
        scene=mesh.scene(state)
        routes=[{tuple(scene.register(np.asarray(seq)).tolist()) for seq in choices} for choices in union]
        tx,rx=(np.asarray(state[k],dtype=float) for k in ("tx_port_positions","rx_port_positions"))
        tx_r,rx_r=(rotations(np.asarray(state[k],dtype=float)) for k in
                   ("tx_port_orientations_rad","rx_port_orientations_rad"))
        packed={}
        checks={}
        for order in (2,3):
            field,stats=scene.solve_order(order,routes,tx,rx,tx_r,rx_r,cfg)
            stats["mixed_visible"]=int(np.count_nonzero(~field["actor_only"])) if field else 0
            stats["actor_only_visible"]=int(np.count_nonzero(field["actor_only"])) if field else 0
            checks[str(order)]=stats
            if not field:
                continue
            field["gain"]=jones(field,cfg["radio"]["carrier_hz"])
            field["material"]=mesh.materials[field["surface_ids"]]
            for k,v in field.items():
                packed[f"{order}_{k}"]=v
        save(dest,**packed)
        write_json(receipt,dict(sha256=digest(dest),plan_sha256=row["sha256"],orders=checks,tick=step["tick"]))
        print("higher",row["id"],index,checks,flush=True)
    references=[specification]
    references.extend(home/f"{i:03d}{s}" for i in range(len(trail["frames"])) for s in (".json",".npz"))
    write_json(final,dict(seconds=perf_counter()-watch,artifacts={p.name:digest(p) for p in references},
        plan_sha256=row["sha256"]))


def compile_mixed(out,rows,cap=128):
    stamp=out/"mixed-bank.json"
    if stamp.exists():
        assert digest(stamp.with_suffix(".npz"))==read(stamp)["sha256"]
        return
    train=[r for r in rows if r["split"]=="train"]
    geom=Mesh(paths(out,train[0])["config"],FirstHit(DEFAULT_HIT),"full64")
    geometry=np.concatenate((geom.static.triangles,geom.actor_tri))
    groups={}
    for order in (2,3):
        sum_power=Counter()
        for row in train:
            home=out/"higher"/row["id"]
            assert (home/"completed.json").exists()
            for i in range(row["frames"]):
                with np.load(home/f"{i:03d}.npz",allow_pickle=False) as z:
                    key=f"{order}_link"
                    if key in z.files:
                        for link,s,g in zip(z[key],z[f"{order}_surface_ids"],z[f"{order}_gain"],strict=True):
                            sum_power[(int(link),*map(int,s))]+=float(abs(g)**2)
        if not sum_power:
            continue
        array=np.array([s for s,_ in sum_power.most_common(cap)])
        ids=array[:,1:]
        for k,v in dict(link=array[:,0],moving=ids>=geom.static_count,
                        triangle=geometry[ids],material=geom.materials[ids],surface=ids).items():
            groups[f"{order}_{k}"]=v
    save(stamp.with_suffix(".npz"),**groups)
    write_json(stamp,dict(sha256=digest(stamp.with_suffix(".npz")),train=[r["id"] for r in train],
         orders={str(k):len(groups.get(f"{k}_link",[])) for k in (2,3)},cap_per_order=cap,
         scope="Training-geometry proposal bank. Each online path is re-solved on the exact finite triangles."))


class StaticScene:
    def __init__(self,mesh):
        self.mesh=mesh

    def clear(self,a,b,actor):
        return self.mesh.clear(a,b,None)


def same_points(a,b):
    return a.shape==b.shape and np.max(np.linalg.norm(a-b,axis=-1),initial=0.)<=1.e-6


def representatives(rays,keys):
    rows={}
    for i,(k,raw) in enumerate(zip(rays["ray_group"],rays["ray_key"],strict=True)):
        if k not in rows or k==raw:
            rows[k]=i
    return [(keys[k],i) for k,i in rows.items()]


def event_modes(root,name,index,keys,planes,f,carrier):
    mode={}
    dir=root/"certified"/f"{name}-rays"
    actor=root/"all-actor"/name/f"{index:03d}.npz"
    path=root/"higher"/name/f"{index:03d}.npz"
    geometry={}
    higher_at_link={}
    with np.load(dir/f"{index:03d}.npz",allow_pickle=False) as archive:
        rays={k:archive[k] for k in ("ray_group","ray_key","points","materials","complex_carrier_gain","length_m")}
        for key,i in representatives(rays,keys):
            link,chain=key
            u,_,t=link
            kind=component(chain)
            if kind==3 and actor.exists():
                continue
            ordered=tuple(planes.key(s,k) for s,k,_ in chain)
            points=rays["points"][i,1:len(chain)+1]
            identity=(u,t,ordered)
            if identity in mode and not same_points(points,geometry[identity]):
                identity=(u,t,ordered,chain)
            geometry[identity]=points
            y=synthesize(rays["complex_carrier_gain"][i],rays["length_m"][i],f)
            mode[identity]=(kind,y,key)
            if kind==4:
                higher_at_link.setdefault((u,t),[]).append((points,rays["materials"][i,:len(chain)]))
    if actor.exists():
        with np.load(actor,allow_pickle=False) as a:
            wave=synthesize(a["gain"],a["length"],f+carrier)
            for (u,t,k,group),y in zip(a["identity"],wave,strict=True):
                mode[int(u),int(t),("mesh",int(group))]=(3,y,None)
    new=0
    matched=0
    if path.exists():
        with np.load(path,allow_pickle=False) as data:
            for order in (2,3):
                if f"{order}_link" not in data.files:
                    continue
                wave=synthesize(data[f"{order}_gain"],data[f"{order}_length"],f+carrier)
                for link,s,point,material,y in zip(data[f"{order}_link"],data[f"{order}_surface_ids"],
                        data[f"{order}_vertices"],data[f"{order}_material"],wave,strict=True):
                    u,t=divmod(int(link),64)
                    if any(same_points(v,point) and np.allclose(law,material,rtol=0.,atol=1.e-9)
                           for v,law in higher_at_link.get((u,t),())):
                        matched+=1
                        continue
                    identity=(u,t,("higher",*map(int,s)))
                    geometry[identity]=point
                    mode[identity]=(4,y,None)
                    higher_at_link.setdefault((u,t),[]).append((point,material))
                    new+=1
    return mode,actor.exists(),dict(new=new,matched=matched)


def scene_at(mesh,planes,cfg,frames,index,keys,f):
    if not keys:
        return set()
    static=reconstruct(keys,frames[index]["physical"],cfg,planes.catalog,StaticScene(mesh),f)
    dynamic=reconstruct(list(static),frames[index]["physical"],cfg,planes.catalog,mesh,f)
    return static.keys()-dynamic.keys()


def decompose(out,row):
    name=row["id"]
    home=out/"closure"
    home.mkdir(exist_ok=True)
    file=home/f"{name}.json"
    if file.exists():
        assert read(file)["arrays_sha256"]==digest(file.with_suffix(".npz"))
        return
    source=out/"certified"/f"{name}.json"
    cert=read(source)
    keys=[(tuple(l),tuple(tuple(x) for x in chain)) for l,chain in cert["keys"]]
    trail=paths(out,row)
    cfg=trail["config"]
    f=frequency_offsets(cfg)
    carrier=cfg["radio"]["carrier_hz"]
    planes=Planes(cfg)
    mesh=Mesh(cfg,FirstHit(DEFAULT_HIT),"full64")
    frames=trail["frames"]
    state_rows,fields,inc,full,counts=[],[],[],[],[]
    previous=None
    for i,frame in enumerate(frames):
        m,has_mesh,higher=event_modes(out,name,i,keys,planes,f,carrier)
        total=np.zeros((5,40,64,64),np.complex128)
        for identity,(kind,y,_) in m.items():
            u,t=identity[:2]
            total[kind,u,t]+=y
        fields.append(total.astype(np.complex64))
        full.append(has_mesh)
        state_rows.append(dict(tick=frame["tick"],full_first=has_mesh,independent_higher=higher,
            modes=np.bincount([v[0] for v in m.values()],minlength=5),coherent=powers(total)))
        if previous is not None and row["kind"]=="event":
            arr=np.zeros((len(CHANGES),40,64,64),np.complex128)
            before,old_mesh=previous
            missing_0=[k for g,(c,_,k) in m.items() if g not in before and c<3 and k is not None]
            missing_1=[k for g,(c,_,k) in before.items() if g not in m and c<3 and k is not None]
            restored=scene_at(mesh,planes,cfg,frames,i-1,missing_0,f)
            blocked=scene_at(mesh,planes,cfg,frames,i,missing_1,f)
            count=Counter()
            for g in before.keys()|m.keys():
                u,t=g[:2]
                if g in before and g in m:
                    category,dy=0,m[g][1]-before[g][1]
                else:
                    birth=g in m
                    kind,w,key=(m if birth else before)[g]
                    dy=w if birth else -w
                    if kind==3:
                        category=1 if birth else 2
                    elif kind==4:
                        category=8 if birth else 9
                    elif birth and key in restored:
                        category=3 if kind==0 else 5
                    elif not birth and key in blocked:
                        category=4 if kind==0 else 6
                    else:
                        category=7
                arr[category,u,t]+=dy
                count[CHANGES[category]]+=1
            diagnostics=powers(arr)
            diagnostics.update(counts=count,actor_first_same_scope=old_mesh==has_mesh,
                    actor_first_full_both=old_mesh and has_mesh,dt_s=(frame["tick"]-frames[i-1]["tick"])*.01)
            flat=arr.reshape(len(arr),-1)
            diagnostics["cross_matrix"]=np.triu(2*(flat.conj()@flat.T).real,k=1)
            counts.append(diagnostics)
            inc.append(arr.astype(np.complex64))
        previous=(m,has_mesh)
    with np.load(source.with_suffix(".npz"),allow_pickle=False) as original:
        raw=original["raw100"]
        unresolved=original["terms100"][:,TERMS.index("unresolved_raw")]
        cert_initial=original["certified"]
        raw_parts=original["raw_components"]
    fields=np.stack(fields)
    common=[dict(certified_to_raw_csi_energy=energy(h.sum(0))/max(energy(y),1e-30),
                 unresolved_raw_energy=energy(u),certified_gap_energy=energy(y-h.sum(0)),
                 native_actor_first_energy=energy(a[3]), certified_actor_first_energy=energy(h[3]))
            for h,y,u,a in zip(fields,raw,unresolved,raw_parts,strict=True)]
    save(file.with_suffix(".npz"),fields=fields,delta_components=inc,full_actor_first=full,ticks=[x["tick"] for x in frames],
         unresolved_raw=unresolved)
    write_json(file,dict(plan_sha256=row["sha256"],arrays_sha256=digest(file.with_suffix(".npz")),
        candidate_certification_sha256=digest(source),components=GROUPS,delta_components=CHANGES,
        frames=state_rows,delta=counts,native_comparison=common,
        isolated_actor_first_gap_energy=energy(fields[:,3]-cert_initial[:,3]),
        scope="Partially certified field. Static common candidate coverage and higher-order discovery are non-exhaustive. Actor first-order is independent full-mesh where flagged. Changes between first-order coverage scopes are explicitly identified."))
    print("closed",name,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode",choices=("common","higher","closure","mixed-bank"))
    p.add_argument("--out",type=Path,default=OUT)
    p.add_argument("--id",action="append",default=[])
    args=p.parse_args()
    rows=read(args.out/"plan.json")["trajectories"]
    if args.mode=="mixed-bank":
        compile_mixed(args.out,rows)
        raise SystemExit
    for row in rows:
        if args.id and row["id"] not in args.id:
            continue
        locks=args.out/"reference-locks"
        locks.mkdir(exist_ok=True)
        with (locks/f"{args.mode}-{row['id']}.lock").open("a") as lock:
            fcntl.flock(lock,fcntl.LOCK_EX)
            if args.mode=="common":
                one(args.out/"certified",row["id"],archive=args.out)
            elif args.mode=="higher":
                independent_higher(args.out,row)
            else:
                decompose(args.out,row)
