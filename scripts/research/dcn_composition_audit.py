"""Use field identity at identical endpoints to separate Actor and background changes."""


import numpy as np

from dcn_capture import OUT
from dcn_data import dynamic_index, read_capture, static_index
from dcn_oracle import energy
from wiwo_ma.neural_sim_v3.native import write_json


def audit(root):
    path,state,*_ = next(row for row in static_index(root)
                         if row[3:] == ("static-00", "control"))
    # Read the frozen configuration rather than assuming common metadata.
    from dcn_capture import read
    carrier = read(path/"native-config.json")["radio"]["carrier_hz"]
    clear = read_capture(path,state,None,carrier,modes=False)
    times, rows = [], []
    rays = []
    for f,s,_,group,arm in dynamic_index():
        if arm != "control":
            continue
        d = read_capture(f,s,None,carrier,modes=False)
        for name in ("tx","rx","tx_r","rx_r"):
            np.testing.assert_array_equal(d["inputs"][name],clear["inputs"][name])
        actor = d["actor_H"].astype(np.complex128)
        difference = d["H"].astype(np.complex128) - clear["H"]
        background = difference - actor
        r = dict(group=group,time_s=s["timestamp"],LOS_link_count=int(d["los"].sum()),
                 actor_orders=d["actor_orders"], actor_energy=energy(actor),
                 static_to_dynamic_background_shift_energy=energy(background),
                 cross_energy=float(2*np.vdot(actor,background).real),total_delta_energy=energy(difference),
                 background_vs_additivity_nmse=energy(background)/max(energy(difference),1e-30),
                 static_reference=path.name)
        rows.append(r)
        times.append(s["timestamp"])
        rays.append(d)
    events = []
    for before,after,l,r in zip(rays,rays[1:],rows,rows[1:]):
        p,q = before["actor_mask"],after["actor_mask"]
        events.append(dict(start=l["group"],end=r["group"],actor_birth_links=int((~p&q).sum()),
                           actor_death_links=int((p&~q).sum()),
                           LOS_birth_links=int((~before["los"]&after["los"]).sum()),
                           LOS_death_links=int((before["los"]&~after["los"]).sum())))
    write_json(root/"dynamic-composition-audit.json",dict(rows=rows,events=events,times_s=times,
               scope="Compare raw reference fields at identical endpoints. The background shift includes reference discovery/multiplicity and is not a pure visibility attribution."))


if __name__=="__main__":
    audit(OUT)
