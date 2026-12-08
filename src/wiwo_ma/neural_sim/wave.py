"""Executable narrow-band vector transport and coherent OFDM synthesis."""
import numpy as np
from scipy.constants import c, epsilon_0
from scipy.spatial.transform import Rotation

SLANTS = {"V": (0.,), "H": (np.pi/2,), "VH": (0., np.pi/2),
          "cross": (-np.pi/4, np.pi/4)}
PATTERNS = ("iso", "dipole", "hw_dipole", "tr38901")


def unit(vector):
    return vector / np.maximum(np.linalg.norm(vector, axis=-1, keepdims=True), 1e-14)


def rotations(angles):
    return Rotation.from_euler("ZYX", angles).as_matrix()


def field(pattern, polarization, ports, rotation, direction):
    """Cartesian electric field from the SDK's default 38.901 model 2."""
    local = np.einsum("...ji,...j->...i", rotation, direction)
    theta = np.arccos(np.clip(local[..., 2], -1., 1.))
    phi = np.arctan2(local[..., 1], local[..., 0])
    cos_t, sin_t = np.cos(theta), np.sin(theta)
    cos_p, sin_p = np.cos(phi), np.sin(phi)
    basis_theta = np.stack([cos_t*cos_p, cos_t*sin_p, -sin_t], axis=-1)
    basis_phi = np.stack([-sin_p, cos_p, np.zeros_like(phi)], axis=-1)
    if pattern == "iso":
        magnitude = np.ones_like(theta)
    elif pattern == "dipole":
        magnitude = np.sqrt(1.5)*sin_t
    elif pattern == "hw_dipole":
        magnitude = np.divide(np.sqrt(1.643)*np.cos(np.pi/2*cos_t), sin_t,
                              out=np.zeros_like(theta), where=sin_t > 1e-8)
    elif pattern == "tr38901":
        width = np.deg2rad(65.)
        attenuation = np.minimum(np.minimum(12*((theta-np.pi/2)/width)**2, 30)
                                 + np.minimum(12*(phi/width)**2, 30), 30)
        magnitude = 10**((8-attenuation)/20)
    else:
        raise ValueError(f"Unsupported antenna pattern {pattern}")
    slant = np.asarray(SLANTS[polarization])[ports]
    vector = np.cos(slant)[..., None]*basis_theta + np.sin(slant)[..., None]*basis_phi
    return np.einsum("...ij,...j->...i", rotation, vector)*magnitude[..., None]


def slab(cosine, epsilon_r, conductivity, thickness, carrier_hz):
    """Vacuum/slab/vacuum TE and TM reflection, ITU-R P.2040-4 Eq. 43."""
    cosine = np.clip(cosine, 1e-9, 1.)
    eta = epsilon_r - 1j*conductivity/(2*np.pi*carrier_hz*epsilon_0)
    root = np.sqrt(eta - (1-cosine*cosine))
    phase = np.exp(-2j*(2*np.pi*carrier_hz/c)*thickness*root)
    te = (cosine-root)/(cosine+root)
    tm = (eta*cosine-root)/(eta*cosine+root)
    return te*(1-phase)/(1-te*te*phase), tm*(1-phase)/(1-tm*tm*phase)


def reflect(electric, incoming, outgoing, normal, material, carrier_hz):
    te_axis = np.cross(incoming, normal)
    singular = np.linalg.norm(te_axis, axis=-1) < 1e-9
    alternative = np.cross(incoming, np.eye(3)[np.argmin(abs(incoming), axis=-1)])
    te_axis = unit(np.where(singular[..., None], alternative, te_axis))
    tm_in, tm_out = np.cross(incoming, te_axis), np.cross(outgoing, te_axis)
    te, tm = slab(abs(np.sum(incoming*normal, axis=-1)), *np.moveaxis(material[..., :3], -1, 0), carrier_hz)
    te_projection = np.sum(electric*te_axis, axis=-1)*te
    tm_projection = np.sum(electric*tm_in, axis=-1)*tm
    return (te_projection[..., None]*te_axis + tm_projection[..., None]*tm_out
            )*np.sqrt(np.maximum(0., 1-material[..., 3]**2))[..., None]


def propagation(length, carrier_hz, offsets_hz):
    """Passband phase once. Amplitude/materials evaluated at carrier, as in SDK."""
    length = np.asarray(length, dtype=np.float64)
    offsets = np.asarray(offsets_hz, dtype=np.float64)
    return c/(4*np.pi*carrier_hz*np.maximum(length[..., None], 1e-9))*np.exp(
        -2j*np.pi*(length[..., None]/c)*(carrier_hz+offsets))


def coherent(coefficients, basis):
    return np.sum(coefficients[..., None]*basis, axis=-2)
