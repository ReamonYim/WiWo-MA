"""Decompose exogenous motion and score deploying MRT/RZF on held-out labels."""

import argparse
from pathlib import Path

import numpy as np

from dcn2_mechanics import packet_rows
from dcn3_runtime import Resident
from dcn4_city import OUT, V3, read, write_json
from dcn4_runtime import ResidentV4


def sd(p, true):
    ref = np.sum(abs(true)**2)
    err = np.sum(abs(p-true)**2)
    co = np.vdot(true, p)
    en = max(float(ref*np.sum(abs(p)**2)), 1e-60)
    return dict(nmse=float(err/max(ref,1e-30)), absolute_error=float(err), reference_energy=float(ref),
                normalized_complex_correlation=float(abs(co)/np.sqrt(en)),
                projection_phase_error_deg=float(abs(np.angle(co))*180/np.pi))


def separable(root):
    result = root/"motion-decomposition.json"
    if result.exists():
        raise FileExistsError(result)
    packs = {}
    for r in read(root/"data"/"manifest.json")["groups"]:
        with np.load(root/"data"/r["filename"], allow_pickle=False) as a:
            packs[r["group"]] = (r["site"], a["packet"].copy(), a["H"].copy(), a["actor_H"].copy())
    contrasts = {
        "A_no_actor_translation": [("space-12",0,"space-12",1),("space-14",0,"space-14",1)],
        "B_no_actor_rotation": [("space-12",0,"space-12",2),("space-14",0,"space-14",2)],
        "C_no_actor_joint": [("space-12",0,"space-12",3),("space-14",0,"space-14",3)],
        "D_actor_frozen_mechanics": [("space-12",4,"space-12",7),("space-14",4,"space-14",7)],
        "E_vehicle_only": [("space-00",4,"space-04",4),("space-01",4,"space-05",4),
                           ("space-03",4,"space-07",4),("space-06",4,"space-10",4)],
        "F_vehicle_and_mechanics": [("space-00",4,"space-04",7),("space-03",4,"space-07",7)],
        "G_receivers_only": [("space-02",4,"space-06",4),("space-06",4,"space-14",4)],
        "H_vehicle_receivers_mechanics": [("space-02",4,"space-10",7)],
    }
    output = {}
    for site in sorted(set(x[0] for x in packs.values())):
        with Resident(V3/"dataset", V3/"model-mesh/frozen.pt", site=site, mesh=V3/"actor-bvh.npz") as old, ResidentV4(root, site=site) as new:
            for label, cases in contrasts.items():
                for g, i, h, j in cases:
                    if packs[g][0]!=site:
                        continue
                    assert site==packs[h][0]
                    p, q = packs[g][1][i], packs[h][1][j]
                    changed = [not np.array_equal(p[lo:hi], q[lo:hi]) for lo,hi in ((0,384),(384,624),(624,640))]
                    expected = [list(x) for x in ((True,False,False),)*4+((False,False,True),(True,False,True),
                                (False,True,False),(True,True,True))]
                    assert changed==expected[list(contrasts).index(label)], (label, g, h, changed)
                    raw = packs[h][2][j]-packs[g][2][i]
                    actor = packs[h][3][j]-packs[g][3][i]
                    pair = np.stack((p,q))
                    x, y = old.query(pair, full=True), new.query(pair, full=True)
                    output.setdefault(label,[]).append(dict(ref=[g,i,h,j], changed=changed,
                        v3=sd(x[1]-x[0],raw), v4=sd(y[1]-y[0],raw),
                        actor_power_fraction=float(np.sum(abs(actor)**2)/max(float(np.sum(abs(raw)**2)),1e-30)),
                        ref_provenance="Two captured immutable 100K fields. E/F/G/H can also contain reference support changes."))
    write_json(result, dict(groups=output, scope="E/F/H include selected development training events. G includes one spatial leave-out."))


def link_scores(actual, estimate, method):
    y, h = (np.moveaxis(a.astype(np.complex128), -1, 1) for a in (actual, estimate))
    hermitian = h.conj().swapaxes(-1, -2)
    users = h.shape[-2]
    noise = 1e-8
    if method=="RZF":
        # Fixed regularization using the common noise/power protocol.
        power = h@hermitian+noise*users*np.eye(users)
        beam = np.linalg.solve(power, h).conj().swapaxes(-1, -2)
    else:
        beam = hermitian
    beam /= np.linalg.norm(beam, axis=-2, keepdims=True).clip(1e-15)
    total = abs(y@beam)**2/users
    diag = total.diagonal(axis1=-1, axis2=-2)
    interference = (total.sum(-1)-diag).clip(0.)
    sinr = diag/(noise+interference)
    per_ue = np.log2(1.+sinr).mean(-2)
    return dict(sum_rate=per_ue.sum(-1), min_rate=per_ue.min(-1), mean_sinr=sinr.mean((1,2)),
                mean_beam_gain=diag.mean((1,2)), mean_interference=interference.mean((1,2)))


def wireless(root):
    result = root/"rzf.json"
    if result.exists():
        raise FileExistsError(result)
    records = [x for x in read(root/"data/manifest.json")["groups"] if x["fold"]!="train"]
    output = {}
    for row in records:
        key = row["group"]
        with np.load(root/"data"/row["filename"], allow_pickle=False) as f:
            h = f["H"][4:]
        with np.load(root/"evaluation"/f"{key}-predictions.npz", allow_pickle=False) as a:
            predicted = {name:a[name][4:] for name in ("v3_mesh", "v3_learn", "spatial_12", "actor_expanded_32",
                                                        "v4", "neural_raw", "neural_cert")}
        output[key] = {method:{name:link_scores(h, value, method) for name, value in dict(native=h,**predicted).items()}
                       for method in ("MRT","RZF")}
    write_json(result, dict(groups=output, noise=1e-8, RZF_lambda="number_of_users x noise",
                            same_TX_power="Equal per-user power; all actual rates on the raw native engineering reference."))


def backcheck(root):
    result = root/"holdout"/"paired-baselines.json"
    if result.exists():
        raise FileExistsError(result)
    table = {}
    for mode in ("route", "policy"):
        folder = root/"holdout"/mode
        frozen = read(folder/"result.json")
        keys = list(frozen["cases"])
        pack = packet_rows([read(folder/key/"physical-state.json") for key in keys])
        targets = []
        for key in keys:
            with np.load(folder/key/"channel.npz", allow_pickle=False) as f:
                targets.append(f["H"][:, 0])
        targets = np.stack(targets)
        with np.load(folder/"predictions.npz", allow_pickle=False) as f:
            predictions = {"v4":np.stack([f[k] for k in keys])}
        for name in ("mesh","learn"):
            with Resident(V3/"dataset", V3/f"model-{name}/frozen.pt", mesh=V3/"actor-bvh.npz") as v3:
                predictions[f"v3_{name}"] = v3.query(pack,full=True)
        table[mode] = {k:dict(MRT=link_scores(targets,h,"MRT"), RZF=link_scores(targets,h,"RZF"),
                             CSI_NMSE=[sd(y,x)["nmse"] for x,y in zip(targets,h,strict=True)])
                       for k,h in dict(native=targets, **predictions).items()}
    write_json(result, dict(evaluation=table, scope="All backends see identical frozen endpoint states, native labels are only for scoring."))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("motion", "wireless", "holdout"))
    p.add_argument("--out", type=Path, default=OUT)
    a = p.parse_args()
    {"motion":separable, "wireless":wireless, "holdout":backcheck}[a.mode](a.out)
