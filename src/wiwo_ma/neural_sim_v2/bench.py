"""Timing and blockage measurements with no SDK labels on the query path."""
from pathlib import Path
from time import perf_counter
import json
import resource

import numpy as np

from wiwo_ma.neural_sim.operators import PhysicalOperators
from wiwo_ma.neural_sim.pilot import group_config, settings
from wiwo_ma.platform.config import ROOT, load
from wiwo_ma.platform.physics import constrained_target
from .simulator import NWaveSimulator
from .town import ACTOR
from .train import percentiles


def timing_rows(reports):
    keys = reports[0].keys()
    return {key:percentiles([r[key] for r in reports]) for key in keys}


def benchmark(output,pilot_path,nodes=24,checkpoint=None):
    config = group_config(settings(pilot_path),"train",0,"sobol",np.full(9,.4))
    engine = NWaveSimulator(nodes=nodes,checkpoint=checkpoint)
    began = perf_counter()
    state = engine.reset(config)
    reset_s = perf_counter()-began
    v1 = PhysicalOperators(config)
    v1_seconds = []
    v2 = {True:[],False:[]}
    for t in (.05,.10,.15,.20,.25,.30,.35,.40):
        sample = engine.step(state,duration_s=t)
        began = perf_counter()
        p = v1.prepare(sample.physical,maximum_order=2)
        p.assemble(v1.bases(p).sum(axis=1))
        v1_seconds.append(perf_counter()-began)
        for enabled in (True,False):
            r = engine.predict_channel(sample,cache=enabled)
            v2[enabled].append(r["timing_seconds"])
    repeated = [engine.predict_channel(state)["timing_seconds"] for _ in range(4)]
    batches = {}
    key = config["base_stations"][0]["panels"][0]["id"]
    for n in (8,32,128):
        # Each target is distinct and legal. 0.10 s is a partial move;
        # the platform still preflights the target throughout the full motion.
        actions = [constrained_target(config,"bs0",key,[float(d),0,0],[0,0,0])
                   for d in np.linspace(-.0015,.0015,n)]
        start = perf_counter()
        branches = engine.batched_evaluate_actions(state,actions,duration_s=.10)
        elapsed = perf_counter()-start
        timings = [r["timing_seconds"] for _,r in branches]
        batches[n] = dict(elapsed_s=elapsed,candidates_per_s=n/elapsed,
                          unique_final_port_states=len({s.physical["tx_port_positions"].tobytes() for s,_ in branches}),
                          timings=timing_rows(timings))
    report = dict(scope="same CPU, reflector, 8 TX, six valid RX ports, 16 tones, complex outputs",
                  v2_mode="learned" if checkpoint else "cached_physical",
                  scene_reset_s=reset_s,geometry_load_bvh_s=engine.field.geometry_build_s,
                  patch_compile_s=engine.field.compile_s,patch_array_bytes=engine.field.patches.bytes,
                  v1_two_bounce_query_s=percentiles(v1_seconds),
                  v2_cold_geometry_varying=timing_rows(v2[True]),
                  v2_no_reuse=timing_rows(v2[False]),
                  v2_same_pose=timing_rows(repeated),batches=batches,
                  process_peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024)
    Path(output).write_text(json.dumps(report,indent=2)+"\n")
    return report


def city_measure(folder,output,nodes=24):
    folder = Path(folder)
    config = load(folder/"dynamic-config.json")
    engine = NWaveSimulator(nodes=nodes,vehicle_receipt=folder/"vehicle-receipt.json")
    start = perf_counter()
    origin = engine.reset(config)
    reset = perf_counter()-start
    track = engine.vehicle.track
    profile = []
    for t in (.05,.10,.15,.20,.25,.30):
        state = engine.step(origin,duration_s=t)
        result = engine.predict_channel(state)
        profile.append(result["timing_seconds"])
    query = engine.predict_channel(origin)
    rigid = origin.physical["actors"][0]
    witness = None
    # Search the measured road for a geometrically clear cross-road link
    # with a moving-mesh-only blockage. No channel or path label is used.
    candidate_t = np.linspace(.45,track.timestamps[-1]-.45,96)
    positions = track.position(candidate_t)
    heading = track.position(candidate_t,1)
    laterals = np.c_[-heading[:,1], heading[:,0],np.zeros(len(heading))]
    laterals /= np.linalg.norm(laterals,axis=1,keepdims=True)
    bvh = engine.field.geometry.visibility
    z = 1.00
    start_points = positions+laterals*4+[0,0,z]
    end_points = positions-laterals*4+[0,0,z]
    static_clear = ~bvh.blocked(start_points,end_points)
    ground_probe = positions.copy()
    ground_probe[:,2] -= .6
    above = positions.copy()
    above[:,2] += .35
    nearby_surface = bvh.blocked(ground_probe,above)
    obstacle_in_ride_height = bvh.blocked(above,positions+[0,0,1.8])
    from wiwo_ma.mechanics import euler_to_matrix
    for i,t in enumerate(candidate_t):
        if not static_clear[i]:
            continue
        test_times = (max(0,t-.45),t,min(track.timestamps[-1],t+.45))
        events = []
        for v in test_times:
            p,r,_,_ = track.pose(v)
            moved = dict(rigid,position_m=p,rotation_matrix=euler_to_matrix(r))
            events.append(bool(engine.vehicle.blocked(start_points[i:i+1],end_points[i:i+1],moved)[0]))
        if events==[False,True,False]:
            witness = dict(times_s=list(test_times),vehicle_blocked=events,static_clear=True,
                           tx_m=start_points[i].tolist(),rx_m=end_points[i].tolist(),
                           scope="Actual carried mesh; geometric segment intersection")
            break
    report = dict(label_source=None,H_shape=list(query["H"].shape),vehicle_mesh_parts=len(engine.vehicle.parts),
                  geometry_bvh_build_s=engine.field.geometry_build_s,node_compile_s=engine.field.compile_s,
                  total_reset_s=reset,runtime=timing_rows(profile),
                  cgroup_peak_process_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
                  geometric_los_cycle=witness,
                  geometric_road_alignment=dict(samples=len(positions),static_surface_near_csv_z=int(nearby_surface.sum()),
                                                 static_vertical_overlaps_above_csv=int(obstacle_in_ride_height.sum())),
                  static_ray_candidates=int(static_clear.sum()))
    Path(output).write_text(json.dumps(report,indent=2)+"\n")
    return report


def verify_compiled_city(folder,library,output):
    """Same geometry, poses, outputs and visibility cache policy in both modes."""
    from .visibility import CompiledVisibility
    folder = Path(folder)
    engine = NWaveSimulator(vehicle_receipt=folder/"vehicle-receipt.json")
    initial = engine.reset(load(folder/"dynamic-config.json"))
    tree = engine.field.geometry.visibility
    began = perf_counter()
    fast = CompiledVisibility(tree,library)
    conversion_s = perf_counter()-began
    rows = []
    for t in (.05,.15,.25,.45,.9,2.):
        state = engine.step(initial,duration_s=t)
        engine.field.visibility.bvh = tree
        a = engine.predict_channel(state,cache=False)
        engine.field.visibility.bvh = fast
        b = engine.predict_channel(state,cache=False)
        rows.append(dict(time=t,los_differences=int(np.sum(a["geometric_LOS"]!=b["geometric_LOS"])),
                         csi_max_abs_difference=float(np.max(abs(a["H"]-b["H"]))),
                         numpy_s=a["timing_seconds"]["total"],compiled_s=b["timing_seconds"]["total"],
                         static_segments=a["timing_seconds"]["static_segments"]))
    report = dict(comparisons=rows,conversion_s=conversion_s,
                  compiled_bvh_bytes=fast.nodes.nbytes+fast.indices.nbytes+fast.triangles.nbytes,
                  numpy_seconds=percentiles([r["numpy_s"] for r in rows]),
                  compiled_seconds=percentiles([r["compiled_s"] for r in rows]),
                  peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024)
    Path(output).write_text(json.dumps(report,indent=2)+"\n")
    return report


def rollout(output,pilot_path,checkpoint):
    spec = settings(pilot_path)
    config = group_config(spec,"test_joint",1,"sobol",np.full(9,.53))
    engine = NWaveSimulator(checkpoint)
    state = engine.reset(config)
    evidence = []
    for i in range(10):
        shift = .001*np.sin((i+1)*.6)
        tilt = np.deg2rad(.045*np.cos(i))
        action = [constrained_target(config,"bs0","panel0",[shift,0,0],[0,0,tilt]),
                  constrained_target(config,"bs0","panel1",[0,shift,0],[0,0,-tilt])]
        state,result = engine.batched_evaluate_actions(state,[action],duration_s=.1)[0]
        observed = engine.partial_observation(result,(0,0,slice(0,2),slice(0,4)))
        independent = engine.predict_channel(state,cache=False)
        error = float(np.max(abs(result["H"]-independent["H"])))
        if not np.array_equal(result["rx_valid"],independent["rx_valid"]) or error>1e-12:
            raise AssertionError("Branch prediction differs from the independent current-state query")
        evidence.append(dict(command=action,time=state.physical["timestamp"],
                             shape=list(result["H"].shape),observed_shape=list(observed["observed_H"].shape),
                             uncached_max_absolute_error=error,
                             actor_pose=state.physical["actors"][0]["position_m"].tolist(),
                             h_power=float(np.sum(abs(result["H"])**2)),timing=result["timing_seconds"]))
    result = dict(scope="10 causal re-queries of current physical state",steps=evidence,
                  independent_native_replay="Unknown")
    Path(output).write_text(json.dumps(result,indent=2)+"\n")
    return result
