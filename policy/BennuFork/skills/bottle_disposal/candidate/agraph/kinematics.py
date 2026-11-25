"""Kinematics view for carry planning on the vendored ``RobotIO`` (encoders, URDF FK, native IK)."""
from __future__ import annotations

from copy import deepcopy
from pathlib import Path
import time

import numpy as np
from scipy.spatial.transform import Rotation
from transforms3d.quaternions import mat2quat

from .vendor.robot_io import IKFailure, origin


class Kinematics:
    def __init__(self, io, pos_tol=.006, rot_tol=.06, link_stride=12, start_tol=.01):
        self.io = io
        self.pos_tol, self.rot_tol, self.start_tol = float(pos_tol), float(rot_tol), float(start_tol)
        self.link_stride = int(link_stride)
        self._links = {}
        self.calls = dict(ik=0, seeded=0, rejected=0)
        self.trajectory_calls = dict(calls=0, ok=0, seconds=0., status={})
        from . import kernel_hash_cache
        self.kernel_hash_cache = (kernel_hash_cache.install(mode='stat') if self.seeded else
                                  dict(installed=False, reason='no_native_seeded_solver'))

    def diagnostics(self):
        from . import kernel_hash_cache
        return dict(ik_calls=dict(self.calls),
                    trajectory_calls=dict(self.trajectory_calls, seconds=round(self.trajectory_calls['seconds'], 3),
                                          status=dict(self.trajectory_calls['status'])),
                    kernel_hash_cache=kernel_hash_cache.report() or self.kernel_hash_cache)

    def base(self, arm):
        return self.io.base_transform(arm)

    def fk(self, arm, q):
        return self.io.tcp(arm, q=np.asarray(q, float))

    def hand_points(self, arm, T, fingers=None):
        return self.io.hand_points(arm, T, fingers)

    def _native_solver(self, arm):
        rm = getattr(self.io, 'rm', None)
        robot = (getattr(self.io, 'arms', None) or {}).get(arm)
        solvers = getattr(rm, 'ik_solver', None) if rm is not None else None
        if robot is None or not isinstance(solvers, dict):
            return None, None
        return solvers.get(getattr(robot, 'robot_name', None)), robot

    @property
    def seeded(self):
        return any(self._native_solver(a)[0] is not None for a in getattr(self.io, 'arms', {}))

    @staticmethod
    def _native_target(robot, T):
        """Native ee target for TCP pose T: link6 = TCP minus ``gripper_bias`` along local X, WXYZ quaternion."""
        return np.r_[T[:3, 3] - T[:3, 0] * float(robot.gripper_bias), mat2quat(T[:3, :3])].tolist()

    def ik(self, arm, T, seed=None):
        """Joint solution for TCP pose T (world)."""
        T = np.asarray(T, float)
        self.calls['ik'] += 1
        solver, robot = self._native_solver(arm)
        if solver is None or seed is None:
            try:
                result = self.io.solve(arm, T)
            except IKFailure:
                self.calls['rejected'] += 1
                raise
            return np.asarray(result['joint_value'], float)
        self.calls['seeded'] += 1
        result = solver.solve_ik_to_joint(np.asarray(seed, float), self._native_target(robot, T),
                                          real_robot_pose=deepcopy(robot.entity_origin_pose))
        if result.get('status') != 'Success':
            self.calls['rejected'] += 1
            raise IKFailure(dict(reason='kinematic_ik_failed', arm=arm, requested_tcp=T.tolist(), seeded=True))
        q = np.asarray(result['joint_value'], float)
        actual = self.fk(arm, q)
        pe = float(np.linalg.norm(actual[:3, 3] - T[:3, 3]))
        re = float(Rotation.from_matrix(actual[:3, :3] @ T[:3, :3].T).magnitude())
        if pe > self.pos_tol or re > self.rot_tol:
            self.calls['rejected'] += 1
            raise IKFailure(dict(reason='fk_validation_failed', arm=arm, position_error=pe, rotation_error=re,
                                 seeded=True))
        return q

    def propose_trajectory(self, arm, T, seed):
        t0 = time.perf_counter()
        T, seed = np.asarray(T, float), np.asarray(seed, float)
        solver, robot = self._native_solver(arm)
        out = dict(arm=arm)
        if solver is None or not callable(getattr(solver, 'plan_path', None)):
            out.update(status='unavailable', reason='no_native_trajectory_planner')
        elif seed.ndim != 1 or not np.isfinite(seed).all():
            out.update(status='bad_seed')
        else:
            try:
                result = solver.plan_path(seed.copy(), self._native_target(robot, T),
                                          real_robot_pose=deepcopy(robot.entity_origin_pose))
            except Exception as exc:
                result = None
                out.update(status='error', error=f'{type(exc).__name__}: {exc}'[:200])
            if result is not None:
                out.update(self._validate_trajectory(arm, T, seed, result))
            elif 'status' not in out:
                out.update(status='malformed', reason='plan_path_returned_none')
        out['seconds'] = round(time.perf_counter() - t0, 4)
        C = self.trajectory_calls
        C['calls'] += 1
        C['ok'] += out['status'] == 'ok'
        C['seconds'] += out['seconds']
        C['status'][out['status']] = C['status'].get(out['status'], 0) + 1
        return out

    def _validate_trajectory(self, arm, T, seed, result):
        if not isinstance(result, dict) or result.get('status') != 'Success':
            return dict(status='native_failed',
                        native_status=result.get('status') if isinstance(result, dict) else None)
        try:
            Q = np.asarray(result.get('position'), float)
        except (TypeError, ValueError):
            return dict(status='malformed', reason='position_not_numeric')
        if Q.ndim != 2 or len(Q) < 1 or Q.shape[1] != len(seed):
            return dict(status='malformed', shape=list(Q.shape), dof=len(seed))
        if not np.isfinite(Q).all():
            return dict(status='nonfinite')
        start = float(np.max(np.abs(Q[0] - seed)))
        if start > self.start_tol:
            return dict(status='wrong_start', start_error=round(start, 4), tol=self.start_tol)
        actual = self.fk(arm, Q[-1])
        pe = float(np.linalg.norm(actual[:3, 3] - T[:3, 3]))
        re = float(Rotation.from_matrix(actual[:3, :3] @ T[:3, :3].T).magnitude())
        if pe > self.pos_tol or re > self.rot_tol:
            return dict(status='wrong_end', position_error=round(pe, 4), rotation_error=round(re, 4))
        return dict(status='ok', qs=Q, waypoints=len(Q), position_error=round(pe, 5), rotation_error=round(re, 5))

    def _link_meshes(self, arm):
        if arm in self._links:
            return self._links[arm]
        robot = self.io.arms[arm]
        tree = getattr(self.io, '_trees', {}).get(arm)
        if tree is None or not hasattr(robot, 'urdf_path'):
            self._links[arm] = None
            return None
        import trimesh
        children = {j.find('child').get('link') for j in tree.findall('joint')}
        roots = {link.get('name') for link in tree.findall('link') if link.get('name') not in children}
        hand = roots | {robot.ee_link_name} | {j.find('child').get('link') for j in tree.findall('joint')
                                               if j.get('name') in robot.gripper_joints_name}
        parts = []
        for link in tree.findall('link'):
            name = link.get('name')
            if name in hand:
                continue
            for collision in link.findall('collision'):
                mesh = collision.find('geometry/mesh')
                if mesh is None:
                    continue
                v = np.asarray(trimesh.load(Path(robot.urdf_path).parent / mesh.get('filename')).vertices)
                v = v[::max(1, self.link_stride)] * np.fromstring(mesh.get('scale', '1 1 1'), sep=' ')
                C = origin(collision.find('origin'))
                parts.append((name, v @ C[:3, :3].T + C[:3, 3]))
        self._links[arm] = parts
        return parts

    def arm_points(self, arm, q=None):
        """World points on this arm's non-hand links at joints q (None = measured); None if unavailable."""
        parts = self._link_meshes(arm) if hasattr(self.io, 'link_transforms') else None
        if not parts:
            return None
        transforms = self.io.link_transforms(arm, q=None if q is None else np.asarray(q, float))
        return np.concatenate([v @ transforms[n][:3, :3].T + transforms[n][:3, 3] for n, v in parts])

    def body_points(self, arm):
        """Measured whole-arm points (links + hand at its live finger opening) for the other-arm obstacle."""
        hand = self.io.hand_points(arm, self.io.tcp(arm), self.io.fingers(arm)) if hasattr(self.io, 'fingers') \
            else self.io.hand_points(arm, self.io.tcp(arm))
        links = self.arm_points(arm)
        return hand if links is None else np.concatenate([links, hand])

    def body_points_at(self, arm, q, fingers=None):
        """PREDICTED whole-arm points (links + hand) at hypothetical joints q by URDF FK only: the physical
        robot is not moved and no measured state is read or written (``fingers`` None = model default)."""
        q = np.asarray(q, float)
        hand = np.asarray(self.hand_points(arm, self.fk(arm, q), fingers), float)
        links = self.arm_points(arm, q)
        return hand if links is None else np.concatenate([links, hand])
