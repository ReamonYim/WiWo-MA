"""Build channel bases from physical state, with no access to RT labels."""
from dataclasses import dataclass
from time import perf_counter
import numpy as np

from wiwo_ma.platform.config import frequency_offsets
from .geometry import Geometry, image_path, path_candidates
from .wave import field, propagation, reflect, rotations, unit


@dataclass
class Prepared:
    features: np.ndarray
    interactions: np.ndarray
    lengths: np.ndarray
    gains: np.ndarray
    orders: np.ndarray
    los: np.ndarray
    users: np.ndarray
    receivers: np.ndarray
    transmitters: np.ndarray
    shape: tuple
    geometry_seconds: float

    def assemble(self, values):
        result = np.zeros((*self.shape,len(values[0])), dtype=np.complex128)
        result[self.users,self.receivers,self.transmitters] = values
        return result

    def mask(self):
        result = np.zeros(self.shape[:2], dtype=bool)
        result[self.users,self.receivers] = True
        return result


class PhysicalOperators:
    def __init__(self,config,candidates=6,interactions=4):
        self.config = config
        self.geometry = Geometry(config,candidates)
        self.interactions = int(interactions)
        if self.interactions < 1:
            raise ValueError("At least one learned interaction slot is required")

    def prepare(self,state,*,maximum_order=2,exhaustive=False,rotation=True,material=True):
        start = perf_counter()
        radio = self.config["radio"]
        rx_map = np.asarray(state["rx_port_map"])
        tx_map = np.asarray(state["tx_port_map"])
        rx_ids, tx_ids = np.indices((len(rx_map),len(tx_map))).reshape(2,-1)
        users = rx_map[rx_ids,0]
        counts = np.bincount(rx_map[:,0])
        local_rx = rx_ids-np.r_[0,np.cumsum(counts[:-1])][users]
        tx = np.asarray(state["tx_port_positions"],float)[tx_ids]
        rx = np.asarray(state["rx_port_positions"],float)[rx_ids]
        tx_angles = np.asarray(state["tx_port_orientations_rad"],float)[tx_ids]
        rx_angles = np.asarray(state["rx_port_orientations_rad"],float)[rx_ids]
        tx_rot,rx_rot = rotations(tx_angles),rotations(rx_angles)
        if not rotation:
            tx_rot = np.broadcast_to(np.eye(3),tx_rot.shape)
            rx_rot = np.broadcast_to(np.eye(3),rx_rot.shape)
        tp,rp = tx_map[tx_ids,-1],rx_map[rx_ids,-1]
        shape = (len(counts),int(max(counts)),len(tx_map))
        surfaces,dynamic = self.geometry.candidates(state,tx,rx,exhaustive=exhaustive)
        carrier = radio["carrier_hz"]
        direct = rx-tx
        distance = np.linalg.norm(direct,axis=-1)
        if np.any(distance<1e-6):
            raise ValueError("Coincident TX/RX is outside the propagation model")
        direction = unit(direct)

        def tx_field(k):
            return field(radio["tx_pattern"],radio["tx_polarization"],tp,tx_rot,k)

        def rx_field(k):
            return field(radio["rx_pattern"],radio["rx_polarization"],rp,rx_rot,-k)

        los = self.geometry.visible([tx,rx],dynamic)
        direct_gain = np.sum(tx_field(direction)*rx_field(direction),axis=-1)*los
        if not self.config["rt"]["los"]:
            direct_gain *= 0
        lengths, gains, order, descriptor = [distance],[direct_gain],[0],[np.zeros((len(tx),17))]
        if self.config["rt"]["specular_reflection"]:
            for sequence in path_candidates(surfaces,maximum_order):
                chain,valid = image_path(tx,rx,sequence)
                valid = self.geometry.visible(chain,dynamic,valid)
                if not np.any(valid):
                    continue
                vectors = [b-a for a,b in zip(chain,chain[1:])]
                rays = [unit(v) for v in vectors]
                electric = tx_field(rays[0]).astype(complex)
                params = []
                for i,surface in enumerate(sequence):
                    value = surface.material if material else np.array([4.,.05,.1,0.])
                    params.append(value)
                    electric = reflect(electric,rays[i],rays[i+1],surface.normal,value,carrier)
                total = sum(np.linalg.norm(v,axis=-1) for v in vectors)
                gain = np.where(valid,np.sum(electric*rx_field(rays[-1]),axis=-1),0.)
                lengths.append(np.where(valid,total,distance))
                gains.append(gain)
                order.append(len(sequence))
                normal = np.broadcast_to(sequence[0].normal,(len(tx),3))
                values = np.broadcast_to(np.mean(params,axis=0),(len(tx),4))
                local = np.c_[(chain[1]-tx)/10,normal,rays[0],rays[-1],values,(total-distance)/10]
                descriptor.append(np.where(valid[:,None],local,0.))

        anchor = np.asarray(state["bs_positions"])[0]
        actor_features = []
        for actor in state["actors"]:
            pos = np.broadcast_to((np.asarray(actor["position_m"])-anchor)/10,tx.shape)
            motion = np.broadcast_to(np.asarray(actor["velocity_m_s"]),tx.shape)
            attitude = np.broadcast_to(np.asarray(actor["rotation_matrix"])[:,0],tx.shape)
            actor_features.append(np.c_[pos,motion,attitude])
        actor_features = np.mean(actor_features,axis=0) if actor_features else np.zeros((len(tx),9))
        features = np.c_[(tx-anchor)/10,(rx-anchor)/10,(tx-anchor),
                         direction,distance/10,tx_angles if rotation else np.zeros_like(tx_angles),
                         rx_angles if rotation else np.zeros_like(rx_angles),tp,rp,
                         tx_map[tx_ids,2],rx_map[rx_ids,1],
                         np.broadcast_to([carrier/1e10,radio["subcarrier_spacing_hz"]/1e6,
                                          radio["bandwidth_hz"]/1e8],(len(tx),3)),los,actor_features]
        lengths,gains = np.stack(lengths,axis=1),np.stack(gains,axis=1)
        orders = np.broadcast_to(order,lengths.shape)
        interactions = np.stack(descriptor,axis=1)
        if not exhaustive:
            # Keep all selected first-order terms in the analytic sum. Rank a
            # fixed number of higher-order hypotheses for the learned operator.
            first = np.flatnonzero(np.asarray(order)<=1)
            second = np.flatnonzero(np.asarray(order)>1)
            rank = np.argsort(-abs(gains[:,second]),axis=1,kind="stable")[:,:self.interactions]
            extra = second[rank]
            chosen = np.c_[np.broadcast_to(first,(len(tx),len(first))),extra]
            lengths = np.take_along_axis(lengths,chosen,axis=1)
            gains = np.take_along_axis(gains,chosen,axis=1)
            orders = np.take_along_axis(orders,chosen,axis=1)
            interactions = np.take_along_axis(interactions,chosen[...,None],axis=1)
        return Prepared(features,interactions,lengths,gains,orders,los,users,local_rx,
                        tx_ids,shape,perf_counter()-start)

    def bases(self,prepared,offsets_hz=None):
        if offsets_hz is None:
            offsets_hz = frequency_offsets(self.config)
        offsets_hz = np.asarray(offsets_hz,float)
        carrier = self.config["radio"]["carrier_hz"]
        if offsets_hz.ndim!=1 or not len(offsets_hz) or not np.isfinite(offsets_hz).all() or np.any(carrier+offsets_hz<=0):
            raise ValueError("Provide finite baseband offsets with positive absolute frequencies")
        return prepared.gains[...,None]*propagation(prepared.lengths,carrier,offsets_hz)
