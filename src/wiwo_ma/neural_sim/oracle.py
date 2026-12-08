"""Optional CPU Sionna oracle, isolated from the frozen native CUDA pipeline."""
import inspect
from time import perf_counter
import numpy as np

from wiwo_ma.platform.config import frequency_offsets
from wiwo_ma.platform.native_rt import arrange_cfr, spatial_devices
from wiwo_ma.platform.physics import box_vertices, BOX_FACES
from wiwo_ma.scene import load_asset


class SionnaCPUOracle:
    def __init__(self,config):
        import mitsuba as mi
        variant = "llvm_ad_mono_polarized"
        if mi.variant() not in (None,variant):
            raise RuntimeError("Run the CPU oracle in a fresh process with the LLVM variant")
        mi.set_variant(variant)
        import drjit as dr
        import sionna.rt as rt
        if rt.__version__!="2.2.0" or mi.variant()!=variant:
            raise RuntimeError("CPU oracle requires Sionna RT 2.2.0 and LLVM")
        started = perf_counter()
        self.mi,self.dr,self.rt = mi,dr,rt
        self.config = config
        self.scene,self.asset = load_asset(config)
        self.scene.frequency = config["radio"]["carrier_hz"]
        for side in ("tx","rx"):
            setattr(self.scene,side+"_array",rt.PlanarArray(num_rows=1,num_cols=1,
                vertical_spacing=.5,horizontal_spacing=.5,
                pattern=config["radio"][side+"_pattern"],polarization=config["radio"][side+"_polarization"]))
        self.actor_handles = {}
        for actor in config["actors"]:
            vertices = box_vertices(actor["size_m"])
            mesh = mi.Mesh("actor_"+actor["id"],len(vertices),len(BOX_FACES),has_vertex_normals=False)
            parameters = mi.traverse(mesh)
            parameters["vertex_positions"] = mi.Float(vertices.astype(np.float32).ravel())
            parameters["faces"] = mi.UInt(BOX_FACES.astype(np.uint32).ravel())
            parameters.update()
            material = rt.ITURadioMaterial(name="actor_mat_"+actor["id"],itu_type=actor["material"],thickness=.01)
            handle = rt.SceneObject(mi_mesh=mesh,name="actor_"+actor["id"],radio_material=material)
            self.scene.add(handle)
            self.actor_handles[actor["id"]] = handle
        self.solver = rt.PathSolver(deterministic=True)
        self.solver.loop_mode = "evaluated"
        self.initialization_seconds = perf_counter()-started

    def solve(self,state):
        started = perf_counter()
        dr,mi,rt = self.dr,self.mi,self.rt
        tx_pol,rx_pol = [len(getattr(self.scene,s+"_array").antenna_pattern.patterns) for s in ("tx","rx")]
        tx,_ = spatial_devices(state,"tx",tx_pol)
        rx,rx_map = spatial_devices(state,"rx",rx_pol)
        for names in (self.scene.transmitters,self.scene.receivers):
            for name in list(names):
                self.scene.remove(name)
        for side,xyz,count,device in (("tx",tx,tx_pol,rt.Transmitter),("rx",rx,rx_pol,rt.Receiver)):
            angles = state[side+"_port_orientations_rad"][::count]
            for i,(position,orientation) in enumerate(zip(xyz,angles)):
                self.scene.add(device(name=f"{side}_{i}",position=position.tolist(),orientation=orientation.tolist()))
        for actor in state["actors"]:
            handle = self.actor_handles[actor["id"]]
            vertices = np.asarray(actor["vertices"],np.float32)
            handle._transform_vertices(lambda _,v=vertices:mi.Point3f(v.T))
            handle.velocity = mi.Vector3f(np.asarray(actor["velocity_m_s"],np.float32).tolist())
            actual = np.asarray(handle.mi_mesh.vertex_positions_buffer()).reshape(-1,3)
            np.testing.assert_array_equal(actual,vertices)
        dr.eval()
        dr.sync_thread()
        update = perf_counter()
        options = {k:v for k,v in self.config["rt"].items() if k in inspect.signature(self.solver).parameters}
        paths = self.solver(scene=self.scene,**options)
        raw = paths.cfr(frequencies=mi.Float(frequency_offsets(self.config)),num_time_steps=1,
                        normalize_delays=False,normalize=False,out_type="numpy")
        H,mask = arrange_cfr(raw,rx_map,np.arange(len(tx)),self.config)
        dr.sync_thread()
        np.testing.assert_array_equal(np.asarray(paths.sources).T,tx)
        np.testing.assert_array_equal(np.asarray(paths.targets).T,rx)
        buf = paths._paths_buffer
        source = np.asarray(buf.source_indices,int)
        target = np.asarray(buf.target_indices,int)
        evidence = dict(path_buffer_size=int(buf.buffer_size),los_spatial=[])
        if len(source):
            if self.config["rt"]["max_depth"]:
                interaction = np.asarray(buf.get_interaction_type(mi.UInt(1),dr.full(mi.Bool,True,len(source))))
            else:
                interaction = np.zeros(len(source),dtype=int)
            evidence["first_interaction_counts"] = dict(zip(*[a.tolist() for a in np.unique(interaction,return_counts=True)]))
            evidence["los_spatial"] = np.c_[target[interaction==0],source[interaction==0]].tolist()
        return H,mask,evidence,dict(total=perf_counter()-started,geometry_update=update-started)
