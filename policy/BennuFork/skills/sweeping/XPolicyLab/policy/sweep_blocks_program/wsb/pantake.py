"""ft7c49: reach-aware dustpan take (left arm)."""

import math

import numpy as np

from . import geom as G
from .variant import V


def unit(v):
    v = np.asarray(v, float)
    return v / max(float(np.linalg.norm(v)), 1e-12)


_X5 = (((0.0, 0.0, 0.0605), (0.0, 0.0, 0.0), 2), ((0.02, 0.0, 0.04), (0.0, 0.0, 0.0), 1),
       ((-0.264, 0.0, 0.0), (3.1416, 0.0, 0.0), 1), ((0.245, 0.0, -0.056), (0.0, 0.0, 0.0), 1),
       ((0.06775, 0.0005, -0.0865), (0.0, 0.0, 0.0), 2), ((0.02895, 0.0, 0.0865), (-3.1416, 0.0, 0.0), 0))


def _rot(ax, a):
    c, s = math.cos(a), math.sin(a)
    if ax == 0:
        return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]])
    if ax == 1:
        return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


_X5_O = [(np.array(o, float), _rot(2, r[2]) @ _rot(1, r[1]) @ _rot(0, r[0]), ax) for o, r, ax in _X5]


def x5_fk(q):
    """link6 pose in the arm base frame, plus every joint axis / origin in that frame (Jacobian)."""
    R = np.eye(3)
    p = np.zeros(3)
    axes, orgs = [], []
    for (o, Ro, ax), a in zip(_X5_O, q):
        p = p + R @ o
        R = R @ Ro
        axes.append(R[:, ax].copy())
        orgs.append(p.copy())
        R = R @ _rot(ax, float(a))
    return R, p, axes, orgs


def _rotvec(R):
    c = max(-1.0, min(1.0, (float(np.trace(R)) - 1.0) / 2.0))
    ang = math.acos(c)
    v = 0.5 * np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
    sn = math.sin(ang)
    if sn < 1e-6:
        return v if ang < 1.0 else np.array([ang, 0.0, 0.0])
    return v * (ang / sn)


def x5_ik(q0, Rt, pt, iters=80, lam=0.01, w_rot=0.3):
    """Damped least squares from q0 (follows q0's branch).  -> joints, position residual (m), rotation residual (deg)."""
    q = np.array(q0[:6], float)
    for _ in range(iters):
        R, p, axes, orgs = x5_fk(q)
        ep = pt - p
        er = _rotvec(Rt @ R.T)
        if float(np.linalg.norm(ep)) < 1e-4 and float(np.linalg.norm(er)) < 1e-3:
            break
        J = np.empty((6, 6))
        for i in range(6):
            J[:3, i] = np.cross(axes[i], p - orgs[i])
            J[3:, i] = w_rot * axes[i]
        dq = J.T @ np.linalg.solve(J @ J.T + lam * lam * np.eye(6), np.concatenate([ep, w_rot * er]))
        n = float(np.linalg.norm(dq))
        if n > 0.25:
            dq *= 0.25 / n
        q = q + dq
    R, p, _, _ = x5_fk(q)
    return q, float(np.linalg.norm(pt - p)), math.degrees(float(np.linalg.norm(_rotvec(Rt @ R.T))))


def rz3(deg):
    c, s = math.cos(math.radians(deg)), math.sin(math.radians(deg))
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


class PanTakeMixin:
    """Planning helpers; the take sequence itself is LeanPolicy.place_dustpan (C41) with the approach swapped."""

    def update_obs(self, obs):
        """C41 observation + the allowed arm joint state (official RGB-only config: joint_states true)."""
        super().update_obs(obs)
        st = (obs or {}).get("state", {}) or {}
        j = {}
        for sd in ("left", "right"):
            v = st.get(f"{sd}_arm_joint_state")
            j[sd] = None if v is None else np.asarray(v, float).reshape(-1)[:6]
        self.obs["joints"] = j

    def pt_base(self, s):
        """Arm base pose (R, p) from the observed ee pose and the FK of the observed joints (None without joints)."""
        q0 = ((self.obs or {}).get("joints") or {}).get(s)
        if q0 is None or q0.size < 6 or not np.all(np.isfinite(q0)):
            return None
        Rf, pf, _, _ = x5_fk(q0)
        pe = np.asarray(self.pose(s), float)
        Rb = G.q_to_mat(pe[3:7]) @ Rf.T
        return q0.copy(), Rb, pe[:3] - Rb @ pf

    def pt_chain(self, s, base, poses, e=0.0):
        """IK chained through [(tcp, R), ...] from the observed joints -> (feasible, worst residual mm, worst rot deg,
        max joint3)."""
        q, Rb, pb = base
        worst = [0.0, 0.0, 0.0]
        for tcp, R in poses:
            tg = self.ee_for(s, tcp, R, e)
            q, rp, rr = x5_ik(q, Rb.T @ G.q_to_mat(tg[3:7]), Rb.T @ (np.asarray(tg[:3], float) - pb))
            worst = [max(worst[0], rp * 1000.0), max(worst[1], rr), max(worst[2], float(q[2]))]
        ok = worst[0] <= V["pt_res_mm"] and worst[1] <= V["pt_rres"] and worst[2] <= V["pt_j3_max"]
        return ok, worst

    def pt_tilt_R(self, s, hp, v, R_v, theta, roll_max, sign):
        """Approach pitched ``theta`` from vertical along the horizontal d: d starts on the handle axis (sign * v) and
        turns toward the radial direction (left home -> hp) while the pad roll stays <= roll_max; the finger closing
        axis f = a x v keeps both pads planes through the handle axis.  f takes the side nearest the vertical take's.
        Returns (R, roll_deg, d)."""
        rh = unit(np.asarray(hp, float)[:2] - np.asarray(self.home[s][:2], float))
        v3 = np.array([v[0], v[1], 0.0])
        d0 = np.asarray(v, float) * sign
        th = math.radians(theta)

        def frame(d):
            a = math.sin(th) * np.array([d[0], d[1], 0.0]) - math.cos(th) * np.array([0.0, 0.0, 1.0])
            f = unit(np.cross(a, v3))
            if float(f @ R_v[:, 1]) < 0.0:
                f = -f
            return a, f, math.degrees(math.asin(min(1.0, abs(float(f[2])))))

        sg = 1.0 if (d0[0] * rh[1] - d0[1] * rh[0]) >= 0.0 else -1.0
        best = d0
        for phi in range(0, 91):
            c, sn = math.cos(math.radians(sg * phi)), math.sin(math.radians(sg * phi))
            d = np.array([c * d0[0] - sn * d0[1], sn * d0[0] + c * d0[1]])
            if frame(d)[2] > roll_max + 1e-6:
                break
            if float(d @ rh) > float(best @ rh):
                best = d
        a, f, roll = frame(best)
        return self.R_ah(a, f), roll, best

    def pt_plan(self, s, hp, v, R_v, tip_h, hh, hp_t, dang):
        """-> plan dict.  kind 'vertical' = C41 commands; 'tilt' = tilted approach with take_tcp / hover helpers."""
        tw = self.table_w(hp)
        n = int(max(float(np.linalg.norm(np.asarray(hp_t) - np.asarray(hp))) / V["drag_step"], abs(dang) / V["drag_rot"])) + 1

        def drag_xy(k):
            return np.asarray(hp, float) + (np.asarray(hp_t, float) - np.asarray(hp, float)) * k / n

        base = self.pt_base(s)
        info = dict(r_home=round(float(np.linalg.norm(np.asarray(hp, float) - np.asarray(self.home[s][:2], float))), 4))
        if base is None:
            self.event("pan_reach", plan="vertical", why="no_joint_state", **info)
            return dict(kind="vertical")
        vert = [(np.array([hp[0], hp[1], tw + 0.08]), R_v), (np.array([hp[0], hp[1], tw + tip_h]), R_v)]
        vert += [(np.array([*drag_xy(k), self.table_w(drag_xy(k)) + tip_h]), rz3(dang * k / n) @ R_v)
                 for k in range(1, n + 1)]
        ok_v, w_v = self.pt_chain(s, base, vert)
        info["vertical"] = [round(x, 2) for x in w_v]
        if ok_v:
            self.event("pan_reach", plan="vertical", why="feasible", **info)
            return dict(kind="vertical")
        theta = V["pt_pitch"]
        h_c = hh - 0.006
        D = float(np.clip(0.65 * hh - 0.006, 0.012, 0.03))
        tried = []
        for roll_max in V["pt_roll_maxes"]:
            for sign in (1.0, -1.0):
                R0, roll, d = self.pt_tilt_R(s, hp, v, R_v, theta, roll_max, sign)
                z_min = 0.004 + 0.069 * math.sin(math.radians(roll)) + 0.01 * math.sin(math.radians(theta))

                def take_tcp(xy, Rz=np.eye(3), R0=R0, z_min=z_min):
                    t = np.array([xy[0], xy[1], self.table_w(xy) + h_c]) + Rz @ (R0[:, 0] * D)
                    t[2] = max(float(t[2]), self.table_w(t[:2]) + z_min)
                    return t

                poses = [(take_tcp(hp) - R0[:, 0] * V["pt_back"], R0), (take_tcp(hp), R0)]
                poses += [(take_tcp(drag_xy(k), rz3(dang * k / n)), rz3(dang * k / n) @ R0) for k in range(1, n + 1)]
                ok_t, w_t = self.pt_chain(s, base, poses)
                tried.append(dict(roll_max=roll_max, sign=sign, ok=ok_t, worst=[round(x, 2) for x in w_t]))
                if ok_t:
                    self.event("pan_reach", plan="tilt", roll_max=roll_max, sign=sign, roll=round(roll, 1),
                               approach=np.round(R0[:, 0], 3).tolist(), D=round(D, 4), h_c=round(h_c, 4),
                               z_min=round(z_min, 4), tried=tried, **info)
                    return dict(kind="tilt", R0=R0, take_tcp=take_tcp, roll=roll)
        self.event("pan_reach", plan="vertical", why="no_feasible_plan", tried=tried, **info)
        return dict(kind="vertical")
