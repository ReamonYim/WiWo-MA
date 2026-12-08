"""Frozen, small native query protocols using the actual constrained mechanics."""
from copy import deepcopy
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np

from wiwo_ma.platform.config import ROOT, load, validate
from wiwo_ma.platform.physics import PhysicalWorld, constrained_target

SMOKE = ("los", "slab")
WITNESS_TX = [2.1046039736317503, -106.05692264491103, 1.2218896644524728]
WITNESS_RX = [3.8284454270282344, -113.86898835402741, 1.2218896644524728]
WITNESS_TIMES = (0., .45, .9)
TURNAROUND_S = 1.2
REFERENCE_SEED = 42
REFERENCE_SAMPLES = 16_000
HIGH_SAMPLES = 64_000


def controlled_config(case, folder):
    cfg = load(ROOT/"configs/platform/reflector.json")
    cfg["actions"], cfg["actors"] = [], []
    cfg["users"][0]["trajectory"] = []
    cfg["radio"].update(tx_polarization="VH", rx_polarization="cross",
                        num_subcarriers=16, bandwidth_hz=16*cfg["radio"]["subcarrier_spacing_hz"])
    cfg["timing"].update(duration_s=2*TURNAROUND_S, mechanics_dt_s=.01, csi_dt_s=.05)
    cfg["rt"].update(max_depth={"los":0, "slab":1, "ma":2}[case], seed=REFERENCE_SEED,
                     los=case!="slab", specular_reflection=case!="los",
                     samples_per_src=REFERENCE_SAMPLES, max_num_paths_per_src=4096, max_display_paths=0)
    if case=="ma":
        panel = cfg["base_stations"][0]["panels"][0]
        panel["position_m"] = [0., -.22, 0.]
        other = deepcopy(panel)
        other.update(id="panel1", position_m=[0., .22, 0.])
        cfg["base_stations"][0]["panels"].append(other)
        for p in (panel,other):
            p["array"].update(rows=1)
    else:
        cfg["base_stations"][0]["panels"][0]["array"].update(kind="single",rows=1,cols=1)
    if case=="slab":
        root = ET.parse(ROOT/"assets/reflector.xml")
        mesh = Path(folder)/"slab.obj"
        vertices = [line for line in (ROOT/"assets/reflector.obj").read_text().splitlines() if line.startswith("v ")][:4]
        mesh.write_text("\n".join([*vertices,"f 1 2 3","f 1 3 4"])+"\n")
        xml = Path(folder)/"slab.xml"
        root.find("shape/string[@name='filename']").set("value",mesh.name)
        root.write(xml,encoding="utf-8")
        cfg["scene"]["xml_path"] = str(xml.resolve().relative_to(ROOT))
    return validate(cfg)


def ma_actions(cfg):
    """Targets in metres and radians. The caller records the attained poses."""
    def command(panel, displacement=0., angle=0.):
        return constrained_target(cfg,"bs0",f"panel{panel}",[displacement,0.,0.],[0.,0.,np.deg2rad(angle)])

    actions = {"control": []}
    for mm in (.5,1.,5.,10.,30.):
        for direction, label in ((1,"plus"),(-1,"minus")):
            actions[f"x_{label}_{mm:g}mm"] = [command(0,direction*mm/1000)]
    for deg in (.05, 3.):
        for direction,label in ((1,"plus"),(-1,"minus")):
            actions[f"yaw_{label}_{deg:g}deg"] = [command(0,angle=direction*deg)]
    actions["translation_yaw"] = [command(0,.01,.5)]
    actions["two_panels"] = [command(0,.01,.5),command(1,-.008,-.4)]
    actions["restore"] = [command(0,.01,.5),command(1,-.008,-.4)]
    return actions


def ma_branch(cfg, name, actions):
    world = PhysicalWorld(cfg)
    if actions:
        world.submit_many(actions)
    intermediate = world.advance_to(TURNAROUND_S)
    if name=="restore":
        world.submit_many([constrained_target(cfg,"bs0",f"panel{i}",[0,0,0],[0,0,0]) for i in range(2)])
    return world.advance_to(2*TURNAROUND_S), intermediate


def town_config(folder):
    cfg = load(Path(folder)/"dynamic-config.json")
    bs = cfg["base_stations"][0]
    panel = bs["panels"][0]
    bs.update(panels=[panel], position_m=WITNESS_TX, orientation_deg=[0,0,0], trajectory=[])
    panel.update(position_m=[0.,0.,0.], orientation_deg=[0.,0.,0.])
    panel["array"].update(kind="single",rows=1,cols=1)
    panel["mechanics"].update(workspace_min_m=[-.15,-.15,-.15], workspace_max_m=[.15,.15,.15])
    cfg["users"] = cfg["users"][:1]
    cfg["users"][0].update(position_m=WITNESS_RX, orientation_deg=[0,0,0], trajectory=[])
    cfg["users"][0]["array"].update(kind="single", rows=1, cols=1)
    cfg["radio"].update(tx_pattern="iso", rx_pattern="iso", tx_polarization="VH", rx_polarization="VH")
    cfg["rt"].update(max_depth=2, max_display_paths=0, samples_per_src=REFERENCE_SAMPLES,
                     max_num_paths_per_src=4096, seed=REFERENCE_SEED)
    return validate(cfg)


def town_micro_actions(cfg):
    bs = cfg["base_stations"][0]
    panel = bs["panels"][0]
    for sign, suffix in ((1,"plus"),(-1,"minus")):
        yield f"x_{suffix}_0.5mm", constrained_target(cfg,bs["id"],panel["id"],
                                                      [sign*.0005,0,0],[0,0,0])
        yield f"yaw_{suffix}_0.05deg", constrained_target(cfg,bs["id"],panel["id"],
                                                           [0,0,0],[0,0,np.deg2rad(sign*.05)])
