import numpy as np

from .controller import ActionError
from .camera_geometry import nominal_cameras, project

ENTRY_ABOVE_TOP_M = .055
SEATED_BELOW_TOP_M = .0445
RETREAT_UP_M = .09
RELEASE_OPENING = 1.
GRASP_FRACTION_FROM_TIP = .78

BASE_XY = {'left': np.array([-.30, -.45]), 'right': np.array([.30, -.45])}

DEPTH_SOURCE = 'sim'
RACK_TOP_ABOVE_TABLE_M = .0599
MODEL_TABLE_Z = None


def set_depth_source(source):
    global DEPTH_SOURCE, MODEL_TABLE_Z
    if source not in ('sim', 'model'):
        raise ValueError(f'Unknown depth source {source!r}')
    DEPTH_SOURCE = source
    MODEL_TABLE_Z = None


def reset_episode():
    global MODEL_TABLE_Z
    MODEL_TABLE_Z = None

PARAMS = {
    'default': dict(grasp_fraction=.78, tcp_up=dict(pregrasp=.0599, grasp=.0010, lift_end=.1200),
                    tilt_deg=(0., 0.), release_tcp_above_top=None),
    'demo': dict(grasp_fraction=.0646 / .115, tcp_up=dict(pregrasp=.059, grasp=.0017, lift_end=.102),
                 tilt_deg=(7.0, 3.6), release_tcp_above_top=.0361),
}


def params_of(name):
    if name not in PARAMS:
        raise ValueError(f'Unknown obsd parameter set {name!r}')
    return PARAMS[name]


def head_cloud(obs, camera='cam_head'):
    """World points (H, W, 3) from the current depth image of one camera."""
    vision = obs['vision'][camera]
    if 'depth' not in vision:
        raise ActionError('obsd needs simulator depth (--env_cfg arx_x5_depth)')
    cam = nominal_cameras(obs['state'])[camera]
    depth = np.asarray(vision['depth'], float)
    h, w = depth.shape
    v, u = np.mgrid[0:h, 0:w]
    rays = np.linalg.solve(cam['K'], np.stack([u.ravel(), v.ravel(), np.ones(h * w)]))
    world = (cam['camera_to_world'][:3, :3] @ (rays * depth.ravel())).T + cam['camera_to_world'][:3, 3]
    return world.reshape(h, w, 3)


def table_and_rack_top(obs):
    """Table plane height and the rack's flat top surface height, from head depth."""
    pc = head_cloud(obs)
    z = pc[..., 2]
    table_points = z[(z > .70) & (z < .80)]
    if table_points.size < 1000:
        raise ActionError('Table plane not visible in head depth')
    table = float(np.median(table_points))
    if DEPTH_SOURCE == 'model':
        global MODEL_TABLE_Z
        if MODEL_TABLE_Z is None:
            MODEL_TABLE_Z = table
        table = MODEL_TABLE_Z
    near = (np.abs(pc[..., 0]) < .16) & (pc[..., 1] > -.08) & (pc[..., 1] < .12)
    raised = z[near & (z > table + .045) & (z < table + .075)]
    if raised.size < 300:
        raise ActionError('Rack top surface not visible in head depth')
    if DEPTH_SOURCE == 'model':
        return table, table + RACK_TOP_ABOVE_TABLE_M
    return table, float(np.median(raised))


def refit_rack(obs, rack):
    """Re-fit the RGB rack grid with its height taken from depth and its pitch free.

    The RGB detector fits a 36 mm model grid; here the column and row pitch are
    measured instead, the height is the depth-measured top surface, and the
    yaw and centre are refined from the same detected hole pixels.
    """
    cam = nominal_cameras(obs['state'])['cam_head']
    table, top = table_and_rack_top(obs)
    idx = np.asarray(rack.get('visible_hole_indices', list(range(10))), int)
    pixels = np.asarray(rack['pixels'], float)
    if len(idx) < 6:
        holes = np.asarray(rack['holes'], float).copy()
        holes[:, 2] = top
        return dict(rack, holes=holes.tolist(), rack_top=top, table=table, pitch_m=None,
                    height_source='current_head_depth')
    r0 = np.asarray(rack['rotation'], float)
    p = np.array([np.arctan2(r0[1, 0], r0[0, 0]), *np.asarray(rack['center'], float)[:2], .036, .036])

    def grid(params):
        yaw, cx, cy, sx, sy = params
        c, s = np.cos(yaw), np.sin(yaw)
        rot = np.array([[c, -s, 0.], [s, c, 0.], [0., 0., 1.]])
        local = np.array([[x * sx, y * sy, 0.] for y in (-.5, .5) for x in (-2, -1, 0, 1, 2)])
        return local @ rot.T + [cx, cy, top], rot

    for _ in range(50):
        err = (project(cam, grid(p)[0][idx])[0] - pixels).ravel()
        jac = np.column_stack([((project(cam, grid(p + np.eye(5)[j] * 1e-6)[0][idx])[0] - pixels).ravel() - err) / 1e-6
                               for j in range(5)])
        step = np.linalg.lstsq(jac, -err, rcond=None)[0]
        p += step
        if np.linalg.norm(step) < 1e-10:
            break
    holes, rot = grid(p)
    residual = np.linalg.norm(project(cam, holes[idx])[0] - pixels, axis=1)
    if not np.isfinite(p).all() or residual.max() > 1.5 or not (.030 < p[3] < .042 and .030 < p[4] < .042):
        raise ActionError('Depth-anchored rack refit inconsistent with the detected holes')
    return dict(rack, holes=holes.tolist(), rotation=rot.tolist(), center=[p[1], p[2], top], rack_top=top, table=table,
                pitch_m=[float(p[3]), float(p[4])], max_reprojection_px=float(residual.max()),
                height_source='current_head_depth', source='current_RGB_holes_depth_height_measured_pitch')


def tube_length(obs, candidate_pixels, table):
    """Length of a lying tube along its detected head-image axis, from head depth."""
    if DEPTH_SOURCE == 'model':
        raise ActionError('Tube length is not measured from model depth; nominal length')
    pc = head_cloud(obs)
    tip = np.asarray(candidate_pixels['tip_pixel'], float)
    cap = np.asarray(candidate_pixels['cap_center_pixel'], float)
    pts = []
    for t in np.linspace(-.05, 1.25, 260):
        u, v = np.rint(tip + (cap - tip) * t).astype(int)
        if 0 <= u < 640 and 0 <= v < 480:
            q = pc[v, u]
            if table + .003 < q[2] < table + .04:
                pts.append((t, q))
    if len(pts) < 20:
        raise ActionError('Tube not resolved in head depth')
    ts = np.array([a for a, _ in pts])
    P = np.array([q for _, q in pts])
    length = float(np.linalg.norm(P[np.argmax(ts)][:2] - P[np.argmin(ts)][:2]))
    if not .07 < length < .17:
        raise ActionError('Measured tube length outside the plausible range')
    return length


def insertion_yaw(arm, hole_index, rack, centre_hole):
    """World wrist yaw for an insertion.

    Outer holes: along the arm-base-to-hole direction. Centre hole, between
    two seated neighbours: perpendicular to the rack rows.
    """
    rot = np.asarray(rack['rotation'], float)
    rack_yaw = float(np.arctan2(rot[1, 0], rot[0, 0]))
    if hole_index == centre_hole:
        return rack_yaw + np.pi / 2
    hole = np.asarray(rack['holes'][hole_index], float)[:2]
    d = hole - BASE_XY[arm]
    return float(np.arctan2(d[1], d[0]))


class MeasuredInsertion:
    """Drop-in replacement for InsertionReference, built from the current rack only.

    Targets are expressed in the hole frame of the depth-anchored rack
    (refit_rack): hole origin at the measured top surface.
    """

    def __init__(self, hole_index, arm='right', centre_hole=2, params='default', grasp_distance=None):
        self.hole_index = hole_index
        self.arm = arm
        self.centre_hole = centre_hole
        p = params_of(params)
        seated = -SEATED_BELOW_TOP_M
        if p['release_tcp_above_top'] is not None and grasp_distance is not None:
            seated = p['release_tcp_above_top'] - float(grasp_distance)
        self.record = dict(id=f'obsd_measured:{arm}:hole{hole_index}:{params}', hole_index=hole_index,
                           entry_tip_hole=[0., 0., ENTRY_ABOVE_TOP_M],
                           seated_tip_hole=[0., 0., seated],
                           release_opening=RELEASE_OPENING,
                           retreat_delta_hole=[0., 0., RETREAT_UP_M],
                           source=dict(measured='current_RGB_and_head_depth', params=params))
        self.last = None

    def target(self, rack, phase, tip=None):
        if 'rack_top' not in rack:
            raise ActionError('obsd insertion needs the depth-anchored rack (refit_rack)')
        r = np.asarray(rack['rotation'], float)
        hole = np.asarray(rack['holes'][self.hole_index], float)
        if phase == 'above_hole':
            local = np.array(self.record['entry_tip_hole'])
        elif phase == 'insert':
            local = np.array(self.record['seated_tip_hole'])
        else:
            raise ActionError('Unsupported insertion phase')
        world = hole + r @ local
        self.last = dict(reference_id=self.record['id'], phase=phase, target_tip_hole=local.tolist(),
                         target_tip_world=world.tolist(), source='current_rack_measured')
        return world

    def yaw(self, rack):
        return insertion_yaw(self.arm, self.hole_index, rack, self.centre_hole)

    def retreat(self, rack):
        return np.array([0., 0., RETREAT_UP_M])

    def context(self):
        return dict(id=self.record['id'], source=self.record['source'], last_transfer=self.last,
                    entry_tip_hole=self.record['entry_tip_hole'], seated_tip_hole=self.record['seated_tip_hole'],
                    release_opening=self.record['release_opening'], retreat_delta_hole=self.record['retreat_delta_hole'],
                    limitation='Rules plus current measurement; no historical trajectory.')


GRASP_TCP_UP_M = dict(pregrasp=.0599, grasp=.0010, lift_end=.1200)
WRIST_ROT_IN_TUBE = np.array([[0., -1., 0.], [0., 0., 1.], [-1., 0., 0.]])
TCP_LOCAL_M = np.array([.145, 0., 0.])


NOMINAL_TUBE_M = .115


def scaled_grasp_distances(tube_length_m, params='default'):
    """(nominal, minimum) grasp distance from the tip for a measured tube.

    Both scale with the measured length; the minimum is 0.077/0.09 of the
    nominal.
    """
    L = float(tube_length_m) if tube_length_m else NOMINAL_TUBE_M
    f = params_of(params)['grasp_fraction']
    return f * L, (.077 / .09) * f * L


def grasp_record(arm, tube_length_m=None, params='default'):
    """Record with the same fields TargetTrack/ReferenceAlignment read, from rules only.

    canonical_anchor() expects anchors in a frame whose +y runs tip-to-cap and
    whose grasp wrist -x is up; this builds them directly in that frame. The
    anchors sit at the reach module's nominal 9 cm; TargetTrack shifts them by
    (grasp_distance - 0.09), and obsd sets grasp_distance from the measured
    tube length (scaled_grasp_distances).
    """
    from .rigid import quaternion
    along = .09
    q = list(quaternion(WRIST_ROT_IN_TUBE))
    anchors = {}
    p = params_of(params)
    for k, h in p['tcp_up'].items():
        wrist = np.array([0., along, h]) - WRIST_ROT_IN_TUBE @ TCP_LOCAL_M
        anchors[k] = dict(step=0, wrist_pose_object_local=[*wrist.tolist(), *q], gripper_observation=1.)
    return dict(id=f'obsd_rule:{arm}:{params}', source=dict(arm=arm, object_label='measured', params=params),
                anchors=anchors, nominal_tcp_object_local_m=[0., along, 0.], measured_tube_length_m=tube_length_m,
                approach_tilt_deg=list(p['tilt_deg']))


def tilt_about_tcp(target, tilt_deg):
    """Tilt a wrist pose's approach axis about its TCP: toward the wrist +y by
    tilt_deg[0] and toward the wrist +z by tilt_deg[1]. TCP position unchanged."""
    from .rigid import rotation, quaternion
    a, b = np.deg2rad(tilt_deg[0]), np.deg2rad(tilt_deg[1])
    if abs(a) < 1e-12 and abs(b) < 1e-12:
        return list(target)
    rz = np.array([[np.cos(a), -np.sin(a), 0.], [np.sin(a), np.cos(a), 0.], [0., 0., 1.]])
    ry = np.array([[np.cos(-b), 0., np.sin(-b)], [0., 1., 0.], [-np.sin(-b), 0., np.cos(-b)]])
    R = rotation(target[3:])
    tcp = np.asarray(target[:3], float) + R @ TCP_LOCAL_M
    Rn = R @ rz @ ry
    return [*(tcp - Rn @ TCP_LOCAL_M).tolist(), *quaternion(Rn)]


def locate_rack_measured(obs, prior=None):
    """locate_rack, then the depth refit: measured top height and hole pitch.

    The prior passed to the RGB detector keeps its support_height equal to the
    measured top, so partial-grid refits stay on the measured surface.
    """
    from .rack_vision import locate_rack
    rgb = locate_rack(obs, prior)
    try:
        return refit_rack(obs, rgb)
    except ActionError:
        if prior is not None and 'rack_top' in prior:
            holes = np.asarray(rgb['holes'], float).copy()
            holes[:, 2] = prior['rack_top']
            return dict(rgb, holes=holes.tolist(), rack_top=prior['rack_top'], table=prior.get('table'),
                        pitch_m=prior.get('pitch_m'), height_source='dated_head_depth')
        raise
