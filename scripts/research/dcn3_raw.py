"""Native Actor decomposition with immutable archives and raw record multiplicity."""

import json

import numpy as np

from nwt_native_support import ACTOR_PREFIX


def native_first_actor(path,offsets):
    first=np.zeros((40,64,len(offsets)),np.complex128)
    for part in sorted(path.glob("paths-*.npz")):
        with np.load(part,allow_pickle=False) as f:
            mapping=json.loads(str(f["object_map_json"]))
            declared=[int(key) for key,val in mapping.items() if val.startswith(ACTOR_PREFIX)]
            one=np.count_nonzero(f["interaction_types"],axis=1)==1
            hit=np.isin(f["object_ids"][:,0],declared)&one
            wave=f["coefficient"][hit,None]*np.exp(-2j*np.pi*f["delay_s"][hit,None]*offsets)
            np.add.at(first,(f["user"][hit],f["tx_port"][hit]),wave)
    return first.astype(np.complex64)
