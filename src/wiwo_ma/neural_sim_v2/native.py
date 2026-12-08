"""Native calibration and bounded development labels, gated on actual Sionna."""
from copy import deepcopy
import inspect
from pathlib import Path
from time import perf_counter
import json
import xml.etree.ElementTree as ET

import numpy as np

from wiwo_ma.platform.config import ROOT, frequency_offsets, load
from wiwo_ma.platform.physics import PhysicalWorld, constrained_target
from wiwo_ma.neural_sim.oracle import SionnaCPUOracle
from wiwo_ma.neural_sim.operators import PhysicalOperators
from .town import ACTOR


def relative_error(predicted,reference):
    return float(np.sum(abs(predicted-reference)**2)/max(np.sum(abs(reference)**2),1e-30))


class CheckCFR:
    def __init__(self,solver,offsets,mi):
        self.solver = solver
        self.__signature__ = inspect.signature(solver)
        self.offsets = offsets
        self.mi = mi
        self.residual = None
        self.seed_override = None

    def __call__(self,*args,**kwargs):
        if self.seed_override is not None:
            kwargs["seed"] = self.seed_override
        paths = self.solver(*args,**kwargs)
        a,delay = paths.cir(normalize_delays=False,num_time_steps=1,out_type="numpy")
        phase = np.exp(-2j*np.pi*np.asarray(delay,dtype=np.float64)[...,None]*self.offsets)
        rebuilt = np.sum(np.asarray(a)[...,0,None]*phase,axis=-2)
        native = paths.cfr(frequencies=self.mi.Float(self.offsets),normalize_delays=False,
                           normalize=False,num_time_steps=1,out_type="numpy")[...,0,:]
        self.residual = relative_error(rebuilt,native)
        return paths


class TownCPUOracle:
    def __init__(self,config,vehicle):
        scene_config = deepcopy(config)
        scene_config["actors"] = []
        self.native = SionnaCPUOracle(scene_config)
        self.native.config = config
        self.vehicle = vehicle
        mi,rt = self.native.mi,self.native.rt
        for i,(vertices,faces,material) in enumerate(vehicle.parts):
            label = f"vehicle_part_{i}"
            mesh = mi.Mesh(label,len(vertices),len(faces),has_vertex_normals=False)
            params = mi.traverse(mesh)
            params["vertex_positions"] = mi.Float(np.asarray(vertices,np.float32).ravel())
            params["faces"] = mi.UInt(np.asarray(faces,np.uint32).ravel())
            params.update()
            bindings = [item for item in self.native.scene.radio_materials.values() if item.name==material]
            if len(bindings)!=1:
                raise ValueError(f"Vehicle part has no unique retained ITU material {material}")
            handle = rt.SceneObject(mi_mesh=mesh,name=label,radio_material=bindings[0])
            self.native.scene.add(handle)
            self.native.actor_handles[label] = handle

    def solve(self,state):
        actor = next(item for item in state["actors"] if item["id"]==ACTOR)
        elements = []
        for i,(vertices,_,_) in enumerate(self.vehicle.parts):
            world = vertices@actor["rotation_matrix"].T+actor["position_m"]
            elements.append(dict(actor,id=f"vehicle_part_{i}",vertices=world))
        return self.native.solve(dict(state,actors=elements))


def single_slab(config,folder):
    """Use the original ground slab with the finite wall faces removed."""
    root = ET.parse(ROOT/"assets/reflector.xml")
    mesh = folder/"calibration-slab.obj"
    original = (ROOT/"assets/reflector.obj").read_text().splitlines()
    vertices = [line for line in original if line.startswith("v ")][:4]
    if len(vertices)!=4:
        raise ValueError("Ground slab source layout changed")
    mesh.write_text("\n".join([*vertices,"f 1 2 3","f 1 3 4"])+"\n")
    xml = folder/"calibration-slab.xml"
    filename = root.find("shape").find("string[@name='filename']")
    filename.set("value",mesh.name)
    root.write(xml,encoding="utf-8")
    config["scene"] = dict(name="reflector",xml_path=str(xml.resolve().relative_to(ROOT)))


def calibration(output):
    report = {"status":"pending","cases":{}}
    try:
        for name,pattern,rx_pol,depth,los in (
            ("los_v","iso","V",0,True),
            ("rotated_dual_los","tr38901","cross",0,True),
            ("slab_dual","tr38901","cross",1,False),
        ):
            cfg = load(ROOT/"configs/platform/reflector.json")
            cfg["actors"],cfg["actions"] = [],[]
            if name=="slab_dual":
                single_slab(cfg,Path(output).resolve().parent)
            for user in cfg["users"]:
                user["trajectory"] = []
            cfg["radio"].update(tx_pattern=pattern,tx_polarization="V" if rx_pol=="V" else "VH",
                                rx_polarization=rx_pol)
            cfg["rt"].update(max_depth=depth,los=los,specular_reflection=depth>0,
                             samples_per_src=20_000,max_num_paths_per_src=10_000)
            oracle = SionnaCPUOracle(cfg)
            checker = CheckCFR(oracle.solver,frequency_offsets(cfg),oracle.mi)
            oracle.solver = checker
            operator = PhysicalOperators(cfg)
            world = PhysicalWorld(cfg)
            original = world.snapshot()
            controls = []
            repeats,folds = [],[]
            for seed in (cfg["rt"]["seed"],cfg["rt"]["seed"],cfg["rt"]["seed"],43,44):
                checker.seed_override = seed
                control,mask,paths,timing = oracle.solve(world.state())
                controls.append(control)
                folds.append(dict(seed=seed,path_count=paths["path_buffer_size"],timing=timing,
                                  cir_cfr_nmse=checker.residual))
            base = controls[0]
            for value in controls[1:]:
                repeats.append(relative_error(value,base))
            p = operator.prepare(world.state(),maximum_order=depth)
            expected = p.assemble(operator.bases(p).sum(1))
            result = dict(backend="Sionna RT 2.2.0 LLVM",pointwise_complex_nmse=relative_error(expected,base),
                          rx_valid=np.array_equal(p.mask(),mask),repeat_nmse=repeats,
                          same_seed_repeat_max_nmse=max(repeats[:2]),seed_sensitivity_max_nmse=max(repeats[2:]),
                          repeats=folds,interventions={})
            report["cases"][name] = result
            checker.seed_override = cfg["rt"]["seed"]
            for key,d,q in (("plus_0.5mm",.0005,0.),("minus_0.5mm",-.0005,0.),
                            ("plus_0.05deg",0.,.05),("minus_0.05deg",0.,-.05)):
                world.restore(original)
                target = constrained_target(cfg,"bs0","panel0",[d,0,0],[0,0,np.deg2rad(q)])
                world.submit_many([target])
                state = world.advance_to(.5)
                H,_,proof,cost = oracle.solve(state)
                p = operator.prepare(state,maximum_order=depth)
                model = p.assemble(operator.bases(p).sum(1))
                effect = relative_error(H,base)
                result["interventions"][key] = dict(relative_effect=effect,delta_nmse=relative_error(
                       model-expected,H-base),above_same_seed_floor=effect>10*max(repeats[:2]+[1e-30]),
                       above_seed_variation=effect>10*max(repeats[2:]+[1e-30]),paths=proof["path_buffer_size"],
                       cir_cfr_nmse=checker.residual,timing=cost,
                       endpoint_delta_m=float(np.linalg.norm(state["tx_port_positions"]-
                                                             original_positions(cfg))))
        criteria = [case["pointwise_complex_nmse"]<=1e-5 and case["rx_valid"] and
                    all(row["cir_cfr_nmse"] is not None and row["cir_cfr_nmse"]<=1e-8 and row["path_count"]>0
                        for row in case["repeats"]) for case in report["cases"].values()]
        effects = report["cases"]["rotated_dual_los"]["interventions"].values()
        resolved = all(sample["above_same_seed_floor"] and sample["above_seed_variation"] for sample in effects)
        report["dual_los_actions_resolved"] = resolved
        report["status"] = "passed" if all(criteria) and resolved else "failed_numerical_comparison"
    except (ImportError,RuntimeError) as error:
        report.update(status="blocked_or_native_runtime_failure",error=f"{type(error).__name__}: {error}")
    Path(output).write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    return report


def original_positions(config):
    return PhysicalWorld(config).state()["tx_port_positions"]


def city_gate(folder,output):
    """Exactly four reduced and six full snapshots after the SDK calibration."""
    from .town import TownWorld, Vehicle
    folder = Path(folder)
    base = load(folder/"dynamic-config.json")
    vehicle = Vehicle(folder/"vehicle-receipt.json")
    records = []
    witness_path = folder.parent/"city-benchmark.json"
    witness = json.loads(witness_path.read_text()).get("geometric_los_cycle") if witness_path.is_file() else None
    reduced_times = [0.,.45,.90,1.20] if witness else [0.,1.,2.,3.]
    for scenario,times in (("reduced",reduced_times),("full",[0.,1.,2.,3.,4.,5.])):
        config = deepcopy(base)
        if scenario=="reduced":
            config["base_stations"][0]["panels"] = config["base_stations"][0]["panels"][:1]
            config["users"] = config["users"][:2]
            if witness:
                bs = config["base_stations"][0]
                bs.update(position_m=witness["tx_m"],trajectory=[])
                panel = bs["panels"][0]
                panel.update(position_m=[0.,0.,0.],array=dict(kind="single",rows=1,cols=1,spacing_m=.05))
                panel["mechanics"].update(workspace_min_m=[-.15,-.15,-.15],
                                          workspace_max_m=[.15,.15,.15])
                config["users"][0].update(position_m=witness["rx_m"],trajectory=[])
        start = perf_counter()
        world = TownWorld(config,vehicle)
        oracle = TownCPUOracle(config,vehicle)
        init = perf_counter()-start
        for t in times:
            state = world.advance_to(t)
            H,mask,paths,timing = oracle.solve(state)
            records.append(dict(scenario=scenario,time_s=t,csi_shape=list(H.shape),
                                bytes=H.nbytes,initialization_s=init,timing=timing,
                                valid_rx=int(mask.sum()),actor_position=state["actors"][0]["position_m"].tolist(),
                                paths=paths))
            Path(output).write_text(json.dumps(dict(backend="Sionna CPU",completed=len(records),
                                                   material_scope="Archived per-part ITU assignments, partly unverified",
                                                   records=records),indent=2)+"\n")
    return records
