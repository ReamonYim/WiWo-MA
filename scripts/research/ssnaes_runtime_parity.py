"""Compare live GPU resident CSI, observation and reward with the frozen operator."""

import argparse
from pathlib import Path

import numpy as np
import torch

from dcn4_city import read, write_json
from dcn_fit import rate
from ssnaes_model import run_field
from ssnaes_physics import OUT
from ssnaes_runtime import ResidentEvolution
from ssnaes_train import episode, load


@torch.inference_mode()
def validate(out):
    target = out / "resident-output-parity.json"
    if target.exists():
        raise FileExistsError(target)
    device = torch.device("cuda:0")
    a,b,_,c,ck = load(out,12,device)
    row = read(out / "dataset/episode-15.json")
    data,y = episode(out,row,device)
    n = 25
    d = (*[x[:n] for x in data[:-1]],data[-1])
    expect_cache = []
    for method, net in (("cir",b),("recurrent",b),("hybrid",c)):
        full = run_field(net,a,*d,ck["nominal"],method=method,initial=y[0])
        observation = full[:,:,:4,::8].reshape(n,-1)
        reward = rate(full,full).sum(-1)
        full_expected = full.cpu().numpy()
        obs_expected = observation.cpu().numpy()
        reward_expected = reward.cpu().numpy()
        full_diff = obs_diff = reward_diff = 0.
        eager_diff = relative_error = 0.
        with (ResidentEvolution(out,method=method) as resident,
              ResidentEvolution(out,method=method,uncaptured=True) as eager):
            resident.reset(1)
            eager.reset(1)
            for j, packet in enumerate(d[0][1:].cpu().numpy(),1):
                resident.clone_state()
                actual = resident.query(packet[None],full=True)[0]
                resident.restore_state()
                seen = resident.query(packet[None])[0]
                full_diff = max(full_diff,float(abs(actual-full_expected[j]).max()))
                obs_diff = max(obs_diff,float(abs(seen[1:]-obs_expected[j]).max()))
                reward_diff = max(reward_diff,float(abs(seen[0]-reward_expected[j])))
                eager_diff = max(eager_diff,float(abs(actual-eager.query(packet[None],full=True)[0]).max()))
                relative_error = max(relative_error,float(
                    (abs(actual-full_expected[j])**2).sum()/(abs(full_expected[j])**2).sum()
                ))
        assert eager_diff < 2e-9, (method,eager_diff)
        expect_cache.append(dict(method=method,steps=n-1,full_CSI_max_abs=full_diff,
                                 observation_max_abs=obs_diff,reward_max_abs=reward_diff,
                                 CSI_vs_offline_NMSE_max=relative_error,
                                 graph_vs_eager_max_abs=eager_diff,
                                 offline_strict_max_abs_threshold=2e-9,
                                 offline_strict_threshold_pass=full_diff < 2e-9))
    write_json(target,dict(device=torch.cuda.get_device_name(device), results=expect_cache,
                           one_initial_anchor_per_method=True, online_RT=0))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,default=OUT)
    validate(p.parse_args().out)
