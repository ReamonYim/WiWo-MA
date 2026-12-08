"""Batch the existing conservative mechanics certificates for independent forks."""

import numpy as np

from nwt_mechanics_fast import BranchWorld
from wiwo_ma.mechanics import euler_to_matrix, rotation_log
from wiwo_ma.platform.config import mechanical_axes
from wiwo_ma.v4.collision import boxes_overlap


class AnchorWorld(BranchWorld):
    def _build_certificates(self):
        panels = [p for _, p in self.panels]
        spec = [p["mechanics"] for p in panels]
        self._pairs = np.tril_indices(len(panels), -1)
        self._half = np.array([np.asarray(p["size_m"]) / 2 for p in panels])
        self._radii = np.array([np.linalg.norm(p["size_m"]) / 2 for p in panels])
        self._speeds = np.array([m["max_speed_m_s"] for m in spec])
        self._envelopes = [
            (
                np.asarray(m["workspace_min_m"]) - 1e-9,
                np.asarray(m["workspace_max_m"]) + 1e-9,
                np.asarray(p["position_m"]),
                euler_to_matrix(p["orientation_deg"]).T,
                tuple(k for k in range(3) if k not in mechanical_axes(m)[0]),
                tuple(k for k in range(3) if k not in mechanical_axes(m)[1]),
                m["max_rotation_rad"] + 1e-8,
            )
            for p, m in zip(panels, spec, strict=True)
        ]

    def _check(self, state):
        if not hasattr(self, "_pairs"):
            self._build_certificates()
        for ctrl, envelope in zip(self.controllers, self._envelopes, strict=True):
            lower, upper, origin, inverse, translation_axes, rotation_axes, limit = (
                envelope
            )
            p = ctrl.state.position
            if (p < lower).any() or (p > upper).any():
                raise ValueError("Mechanical workspace violation")
            displacement = p - origin
            rotation = rotation_log(ctrl.state.rotation @ inverse)
            if any(abs(displacement[k]) > 1e-8 for k in translation_axes) or any(
                abs(rotation[k]) > 1e-8 for k in rotation_axes
            ):
                raise ValueError("Command exceeds mechanism degrees of freedom")
            if np.linalg.norm(rotation) > limit:
                raise ValueError("Mechanical orientation envelope exceeded")

        x, r = state["positions"], state["rotations"]
        i, j = self._pairs
        # Widen the broad phase, then use the original scalar predicate for
        # near pairs. Only the unchanged SAT check can declare a collision.
        near = (
            np.linalg.norm(x[i] - x[j], axis=1)
            <= self._radii[i] + self._radii[j] + 2e-10
        )
        for k, l in zip(i[near], j[near], strict=True):
            if np.linalg.norm(x[k] - x[l]) <= self._radii[k] + self._radii[l] + 1e-10:
                if boxes_overlap(x[k], r[k], self._half[k], x[l], r[l], self._half[l]):
                    raise ValueError("Panel collision")
        actor_geometry = [
            (
                a["position_m"],
                a["rotation_matrix"],
                np.asarray(a["size_m"]) / 2,
                np.linalg.norm(a["size_m"]),
            )
            for a in state["actors"]
        ]
        nearby = []
        for x_a, r_a, half_a, diameter in actor_geometry:
            radius = self._radii + diameter / 2
            nearby.append(
                (
                    x_a,
                    r_a,
                    half_a,
                    radius,
                    np.linalg.norm(x - x_a, axis=1) <= radius + 1e-10,
                )
            )
        for k in range(len(x)):
            for x_a, r_a, half_a, radius, possible in nearby:
                if possible[k] and np.linalg.norm(x[k] - x_a) <= radius[k]:
                    if boxes_overlap(x[k], r[k], self._half[k], x_a, r_a, half_a):
                        raise ValueError("Panel/actor collision")

    def _advance_tick(self):
        self._inside_tick = True
        try:
            before = self.state()
            dt = self.config["timing"]["mechanics_dt_s"]
            end = (self.tick + 1) * dt
            for controller in self.controllers:
                controller.advance(dt, timestamp_end=end)
            self.tick += 1
            for j, (tick, _) in list(self.auto_stops.items()):
                if self.tick >= tick:
                    self.controllers[j].command({"type": "stop"})
                    del self.auto_stops[j]
            after = self.state()
            self._check(after)
            i, j = self._pairs
            x = before["positions"]
            motion = np.linalg.norm(after["positions"] - x, axis=1)
            motion_r = np.linalg.norm(
                after["rotations"] - before["rotations"], axis=(1, 2)
            )
            speed = self._speeds + np.linalg.norm(before["velocities"], axis=1)
            distance = np.linalg.norm(x[i] - x[j], axis=1)
            clearance = (
                distance - (speed[i] + speed[j]) * dt - self._radii[i] - self._radii[j]
            )
            near = (
                motion[i] + motion[j] + motion_r[i] + motion_r[j] >= 1e-14 - 1e-18
            ) & (clearance <= 1e-10)
            for k, l in zip(i[near], j[near], strict=True):
                moving = np.linalg.norm(after["positions"][k] - x[k]) + np.linalg.norm(
                    after["positions"][l] - x[l]
                )
                rotating = np.linalg.norm(
                    after["rotations"][k] - before["rotations"][k]
                ) + np.linalg.norm(after["rotations"][l] - before["rotations"][l])
                if moving + rotating < 1e-14:
                    continue
                speed_exact = sum(
                    self._speeds[m] + np.linalg.norm(before["velocities"][m])
                    for m in (k, l)
                )
                if (
                    np.linalg.norm(x[k] - x[l]) - speed_exact * dt
                    <= self._radii[k] + self._radii[l]
                ):
                    raise ValueError(
                        "Cannot certify collision clearance for moving panels"
                    )
        finally:
            self._inside_tick = False
