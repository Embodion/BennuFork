"""Pure geometry for press_by_number_program.

Quaternions are [w, x, y, z].  Nothing here knows the camera intrinsics or
extrinsics: the image -> world mapping is fitted inside the episode from the
robot's own fingertip observations (see ``DepthModel``).
"""

import itertools
import math

import numpy as np




def q_mul(a, b):
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return np.array(
        [
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        ]
    )


def q_axis_angle(axis, ang_rad):
    axis = np.asarray(axis, float)
    axis = axis / np.linalg.norm(axis)
    return np.concatenate([[math.cos(ang_rad / 2)], math.sin(ang_rad / 2) * axis])


def q_to_mat(q):
    w, x, y, z = np.asarray(q, float) / np.linalg.norm(q)
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )


def q_angle_deg(a, b):
    d = abs(float(np.dot(a, b)) / (np.linalg.norm(a) * np.linalg.norm(b)))
    return math.degrees(2 * math.acos(min(1.0, d)))


def q_slerp(a, b, t):
    a = np.asarray(a, float) / np.linalg.norm(a)
    b = np.asarray(b, float) / np.linalg.norm(b)
    d = float(np.dot(a, b))
    if d < 0:
        b, d = -b, -d
    if d > 0.9995:
        r = a + t * (b - a)
        return r / np.linalg.norm(r)
    th = math.acos(d)
    return (math.sin((1 - t) * th) * a + math.sin(t * th) * b) / math.sin(th)


def down_quat(home_q, pitch_deg=90.0):
    """Pitch the home orientation so its approach (+x) axis points ``pitch_deg`` below horizontal."""
    x = q_to_mat(home_q)[:, 0]
    xh = np.array([x[0], x[1], 0.0])
    if np.linalg.norm(xh) < 1e-6:
        return np.asarray(home_q, float)
    xh /= np.linalg.norm(xh)
    axis = np.cross(xh, [0.0, 0.0, -1.0])
    home_pitch = math.degrees(math.asin(max(-1.0, min(1.0, -x[2]))))
    return q_mul(q_axis_angle(axis, math.radians(pitch_deg - home_pitch)), home_q)


def step_toward(cur, goal, max_step, rot_step_deg=15.0):
    """One bounded step of a 7-d pose (xyz + quaternion) toward ``goal``."""
    cur = np.asarray(cur, float)
    goal = np.asarray(goal, float)
    d = goal[:3] - cur[:3]
    n = float(np.linalg.norm(d))
    if n > max_step:
        d = d / n * max_step
    ang = q_angle_deg(cur[3:], goal[3:])
    t = 1.0 if ang <= rot_step_deg else rot_step_deg / ang
    return np.concatenate([cur[:3] + d, q_slerp(cur[3:], goal[3:], t)])




class DepthModel:
    """World point of an image feature from its pixel and depth, fitted online.

    For a pinhole camera with ``d`` the distance to the image plane, the camera
    frame point is ``d * K^-1 [u, v, 1]`` and the world point is
    ``R d K^-1 [u, v, 1] + c``: linear in the unknowns ``A = R K^-1`` (3x3) and
    ``c``.  Each arm's fingertip feature sits at a fixed offset from its
    reported end-effector position while the wrist orientation is held, so the
    model maps (u, v, d) of a feature to that arm's end-effector position with
    one intercept per arm:

        ee_xyz = A @ [d u, d v, d] + t_arm

    Points must not all lie on one plane (the policy uses two heights).
    """

    def __init__(self, A, t, residuals, n_used, arms):
        self.A = A
        self.t = t
        self.residuals = residuals
        self.n_used = n_used
        self.arms = arms

    @staticmethod
    def _features(uvd):
        uvd = np.atleast_2d(np.asarray(uvd, float))
        u, v, d = uvd[:, 0], uvd[:, 1], uvd[:, 2]
        return np.stack([d * u, d * v, d], axis=1)

    @classmethod
    def _solve(cls, sub, used_arms):
        F = cls._features([s[1] for s in sub])
        onehot = np.array([[1.0 if s[0] == a else 0.0 for a in used_arms] for s in sub])
        X = np.hstack([F, onehot])
        Y = np.array([s[2] for s in sub], float)
        if np.linalg.matrix_rank(X) < X.shape[1]:
            return None
        W, *_ = np.linalg.lstsq(X, Y, rcond=None)
        res = np.linalg.norm(X @ W - Y, axis=1)
        return W, res

    @classmethod
    def fit(cls, samples, arms=("left", "right"), max_drop=2, outlier_m=0.05, max_combos=3000, spare=4):
        """``samples``: list of (arm, (u, v, d), ee_xyz).  Returns a model or None (too few samples).

        Gross outliers are handled by exhaustive search over the sets of up to
        ``max_drop`` removed samples: the smallest removal set whose refit
        explains every kept sample within ``outlier_m`` wins (ties: lowest RMS);
        removal never goes below ``n_floor`` kept samples.
        """
        samples = [s for s in samples if s[0] in arms and s[1][2] is not None]
        used_arms = tuple(a for a in arms if any(s[0] == a for s in samples))
        if not used_arms:
            return None
        n = len(samples)
        n_floor = 3 + len(used_arms) + spare
        if n < n_floor:
            return None
        fallback = None
        for k in range(0, max_drop + 1):
            if n - k < n_floor:
                break
            combos = list(itertools.islice(itertools.combinations(range(n), k), max_combos))
            best = None
            for drop in combos:
                keep = [i for i in range(n) if i not in drop]
                sub = [samples[i] for i in keep]
                if len({x[0] for x in sub}) < len(used_arms):
                    continue
                r = cls._solve(sub, used_arms)
                if r is None:
                    continue
                rms = float(np.sqrt(np.mean(r[1] ** 2)))
                if best is None or rms < best[0]:
                    best = (rms, keep, r)
            if best is None:
                continue
            fallback = best
            if best[2][1].max() <= outlier_m:
                break
        if fallback is None:
            return None
        rms, keep, (W, res) = fallback
        A = W[:3].T
        t = {a: W[3 + i] for i, a in enumerate(used_arms)}
        m = cls(A, t, res, len(keep), used_arms)
        m.kept = keep
        return m

    @property
    def rms(self):
        return float(np.sqrt(np.mean(self.residuals ** 2))) if len(self.residuals) else None

    def ee_for(self, arm, uvd):
        """End-effector position that puts ``arm``'s fingertip feature at the image point (u, v, d)."""
        return (self._features(uvd) @ self.A.T + self.t[arm])[0]

    def project(self, arm, ee_xyz):
        """Inverse: image (u, v, d) of ``arm``'s fingertip feature for an end-effector position."""
        p = np.asarray(ee_xyz, float) - self.t[arm]
        q = np.linalg.solve(self.A, p)
        d = q[2]
        if abs(d) < 1e-9:
            return None
        return np.array([q[0] / d, q[1] / d, d])
