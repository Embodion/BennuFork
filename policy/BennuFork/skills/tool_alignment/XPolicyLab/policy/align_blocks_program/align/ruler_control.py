"""Use the observed straightedge as the pusher; no direct block manipulation."""
import math

import cv2
import numpy as np
from . import geom, perception as P, pushing as PU, ruler as R


RULER_MAX_HEIGHT = .045
FLUSH_DEG = 3.
FLUSH_MARGIN = .010
MEASURE_BACK = .030
RETREAT = .040
ROTATE_FROM = .150
ROT_MAX = 10.
ROT_GAIN = .020
CLEAR_LOSS = .003


def flush_travel(rel_deg, side, mu=PU.MU, ds=.0005, limit=.15):
    """Edge travel past first contact until a square block turns flush.

    Quasi-static flat pusher on the block's leading corner with the same
    ellipsoidal limit surface as ``pushing.PushModel`` (uniform square,
    c^2 = side^2 / 6).  ``rel_deg`` is the measured block axis relative to the
    edge; ``side`` the measured outline size.
    """
    a = math.radians(((float(rel_deg) + 45.) % 90.) - 45.)
    c2 = side * side / 6.
    travelled = 0.
    while abs(a) > math.radians(FLUSH_DEG) and travelled < limit:
        sa, ca = math.sin(abs(a)), math.cos(abs(a))
        rx = math.copysign(1., a) * .5 * side * (sa - ca)
        ry = -.5 * side * (sa + ca)
        M = np.array([[1 + ry * ry / c2, -rx * ry / c2], [-rx * ry / c2, 1 + rx * rx / c2]])
        f = np.linalg.solve(M, np.array([0., 1.]))
        ang = math.atan2(f[0], f[1])
        if abs(ang) > math.atan(mu):
            edge = math.copysign(math.atan(mu), ang)
            f = np.array([math.sin(edge), math.cos(edge)])
            f = f / float((M @ f)[1])
        a += (rx * f[1] - ry * f[0]) / c2 * ds
        travelled += ds
    return travelled


def rotation_travel(p, cube, rw):
    """Measured block -> extra edge travel it needs past contact (metres)."""
    if cube.get("angle_world") is None or cube.get("poly_px") is None or len(cube["poly_px"]) < 3:
        return 0.
    poly_w = geom.map_points(p._push_map(), np.asarray(cube["poly_px"], dtype=np.float64))
    (_, _), (w, h), _ = cv2.minAreaRect(poly_w.astype(np.float32))
    side = float(min(w, h))
    if not np.isfinite(side) or side <= 1e-3:
        return 0.
    rel = math.degrees(cube["angle_world"] - math.atan2(rw["direction"][1], rw["direction"][0]))
    return flush_travel(rel, side)


def turned(v, deg):
    t = math.radians(deg)
    return np.array([v[0] * math.cos(t) - v[1] * math.sin(t), v[0] * math.sin(t) + v[1] * math.cos(t)])


def rotation_plan(p, cubes, rw):
    """(angle deg, travel m) of the push direction for a long plan.

    For each candidate angle the edge is the measured one turned about its
    centre: per block the gap along the turned normal plus its corner-first
    turn at the new relative angle (same inputs as the straight plan).  An
    angle that brings the closest along-edge neighbours more than CLEAR_LOSS
    closer than the straight push does is not used.
    """
    H = p._push_map()
    if H is None:
        return 0., None
    c0 = np.asarray(rw["centre"], float)
    ed = math.atan2(rw["direction"][1], rw["direction"][0])
    blocks = []
    for c in cubes:
        if c.get("angle_world") is None or c.get("poly_px") is None or len(c["poly_px"]) < 3:
            return 0., None
        poly = geom.map_points(H, np.asarray(c["poly_px"], dtype=np.float64))
        (_, _), (w, h), _ = cv2.minAreaRect(poly.astype(np.float32))
        side = float(min(w, h))
        if not np.isfinite(side) or side <= 1e-3:
            return 0., None
        blocks.append((poly, np.asarray(c["world_xy"], float), side, math.degrees(c["angle_world"] - ed)))

    def plan(theta):
        n, d = turned(rw["normal"], theta), turned(rw["direction"], theta)
        gaps = [float(np.min((poly - c0) @ n)) for poly, _, _, _ in blocks]
        need = max(max(gaps) + .025,
                   max(g + flush_travel(rel - theta, side) for g, (_, _, side, rel) in zip(gaps, blocks)) + FLUSH_MARGIN)
        along = sorted((float((xy - c0) @ d), side) for _, xy, side, _ in blocks)
        spacing = min(b[0] - a[0] - .5 * (a[1] + b[1]) for a, b in zip(along, along[1:]))
        return need, spacing

    need0, space0 = plan(0.)
    best = (0., need0)
    for theta in np.arange(-ROT_MAX, ROT_MAX + .5, 1.):
        need, space = plan(float(theta))
        if space < space0 - CLEAR_LOSS:
            continue
        if need < best[1] - 1e-9 or (abs(need - best[1]) <= 1e-9 and abs(theta) < abs(best[0])):
            best = (float(theta), need)
    if best[1] > need0 - ROT_GAIN:
        return 0., need0
    return best


def height_above_table(plane, depth):
    """Metres of each pixel above the fitted table plane along the camera ray."""
    h, w = depth.shape
    uu, vv = np.meshgrid(np.arange(w, dtype=np.float64), np.arange(h, dtype=np.float64))
    with np.errstate(divide="ignore", invalid="ignore"):
        table = 1. / plane.predict_inv_depth(np.stack([uu, vv], -1))
    out = table - depth
    out[~np.isfinite(out)] = np.inf
    return out


def fresh_edge(p, reference, extent=None, diag=None):
    """A current image measurement; never replace missing data with an old line.

    ``extent`` (a measured line) bounds the pixels along the edge to that
    line's ends, so nearby light structures past the ruler ends cannot join
    the fit while the edge moves along its normal.  Within that extent the
    fingers holding the edge cut it into pieces; the pieces are one edge.
    ``diag`` (a dict) receives pixel counts after each filter stage.
    """
    img, depth = p.head_rgb(), p.head_depth()
    if img is None or depth is None or p.plane is None or not p.plane.ok:
        return None
    block_mask = p.colour.mask(img) if p.colour is not None and p.colour.ok else None
    yy, xx = np.indices(depth.shape)
    band = np.ones(depth.shape, bool)
    if reference is not None:
        dist = ((xx - reference["centre"][0]) * reference["normal"][0]
                + (yy - reference["centre"][1]) * reference["normal"][1])
        band &= np.abs(dist) < 25.
    if extent is not None:
        along = ((xx - extent["centre"][0]) * extent["direction"][0]
                 + (yy - extent["centre"][1]) * extent["direction"][1])
        band &= np.abs(along) <= .5 * extent["length"] + 10.
    stages = [("colour", R.candidate_mask(img, np.ones(depth.shape, bool), block_mask)),
              ("protrusion", p.plane.protrusion(depth)),
              ("table", None),
              ("height", height_above_table(p.plane, depth) <= RULER_MAX_HEIGHT)]
    table = p._table_img_mask(p.plane)
    if table is not None:
        stages[2] = ("table", cv2.dilate(table.astype(np.uint8), np.ones((31, 31), np.uint8)).astype(bool))
    mask = band.copy()
    for name, m in stages:
        if m is not None:
            mask &= m
        if diag is not None:
            diag[name] = int(mask.sum())
    line = R.fit_line(mask, min_len=80., iters=150, gap=120. if extent is not None else 22.)
    if diag is not None:
        diag["length"] = None if line is None else round(line["length"], 1)
    if line is None:
        return None
    if reference is not None:
        if abs(float(line["direction"] @ reference["direction"])) < np.cos(np.radians(20)):
            return None
        if line["length"] < .45 * reference["length"]:
            return None
    return line


def supports(rw, stand_off=.035):
    """Two separated contacts behind the observed edge, ordered by world x."""
    points = [rw["p0"] + t * (rw["p1"] - rw["p0"]) - stand_off * rw["normal"]
              for t in (.25, .75)]
    return dict(zip(("left", "right"), sorted(points, key=lambda xy: xy[0])))


def push_with_ruler(p):
    sides = ("left", "right")
    if any(s not in p.H or s not in p.z_contact for s in sides):
        p.tracker.event("ruler_abort", why="two_calibrated_arms_required")
        return False
    for attempt in range(6):
        cubes, plane = p.see_cubes(p.push_side, depth_fallback=True)
        diag = {}
        line = fresh_edge(p, p.ruler_px, diag=diag)
        if len(cubes) == 3 and line is not None:
            break
        img, depth = p.head_rgb(), p.head_depth()
        colour_ok = img is not None and p.colour is not None and p.colour.ok
        colour_px = int(p.colour.mask(img).sum()) if colour_ok else None
        depth_only = None
        if depth is not None and plane is not None and plane.ok:
            depth_only = len(P.select_cubes(P.protruding_blobs(plane, depth, min_area=60), n=3))
        p.tracker.event("prepush_missing", attempt=attempt, cubes=len(cubes), edge=line is not None,
                        colour_px=colour_px, depth_only=depth_only, **diag)
        yield p._action({})
    if len(cubes) != 3 or line is None:
        p.save_debug_frame("initial_missing")
        p.tracker.event("ruler_abort", why="initial_observation_missing", cubes=len(cubes), edge=line is not None)
        return False
    rw = p.ruler_world(line, [c["world_xy"] for c in cubes])
    gaps = [p.distance_to_ruler(c, rw) for c in cubes]
    if any(g is None or not 0. <= g <= .18 for g in gaps):
        p.tracker.event("ruler_abort", why="observed_geometry_out_of_reach", gaps=gaps)
        return False
    direction = rw["normal"].copy()
    fixed_H = p._push_map().copy()
    origin = geom.map_points(fixed_H, line["centre"][None])[0]
    targets = supports(rw)
    turns = [rotation_travel(p, c, rw) for c in cubes]
    straight = max(max(gaps) + .025, max(g + t for g, t in zip(gaps, turns)) + FLUSH_MARGIN)
    theta, need = 0., straight
    if straight >= ROTATE_FROM:
        theta, need = rotation_plan(p, cubes, rw)
        if need is None:
            theta, need = 0., straight
    wanted = min(.18, need)
    push_dir = turned(direction, theta)
    p.tracker.event("ruler_plan", normal=np.round(direction, 4),
                    supports={s: np.round(v, 4) for s, v in targets.items()},
                    wanted=round(wanted, 4), gaps=np.round(gaps, 4), turns=np.round(turns, 4),
                    straight=round(straight, 4), theta=round(theta, 1))
    p.save_debug_frame("ruler_start") if hasattr(p, "save_debug_frame") else None
    for s in sides:
        p.grip[s] = 0.

    def goals(xys, height):
        return {s: np.array([*xys[s], p.z_contact[s] + height, *p.qdown[s]]) for s in sides}

    def go_both(dest, limit, tolerance=.008):
        limit = min(limit, max(0, p._runway() - p.reserve))
        yield from p.move_both(dest, max_actions=limit, tol=tolerance)
        return all(np.linalg.norm(p.pose(s)[:3] - dest[s][:3]) <= tolerance + .002 for s in sides)

    here = {s: p.pose(s)[:2].copy() for s in sides}
    if not (yield from go_both(goals(here, .06), 6)):
        p.tracker.event("ruler_abort", why="lift_unreachable")
        return False
    probes = {s: targets[s] - MEASURE_BACK * direction for s in sides}
    if not ((yield from go_both(goals(probes, .06), 15)) and (yield from go_both(goals(probes, .004), 8, .005))):
        p.tracker.event("measure_back_unreached", poses={s: np.round(p.pose(s)[:3], 4) for s in sides})
        if not (yield from go_both(goals({s: p.pose(s)[:2].copy() for s in sides}, .06), 4)):
            p.tracker.event("ruler_abort", why="lift_unreachable")
            return False
        if not (yield from go_both(goals(targets, .06), 15)):
            p.tracker.event("ruler_abort", why="approach_unreachable")
            return False
        if not (yield from go_both(goals(targets, .004), 8, .005)):
            p.tracker.event("ruler_abort", why="descent_blocked")
            return False
    for s in sides:
        error = yield from p.refine_here(s, normal=direction)
        if error is None:
            p.tracker.event("refine_skipped", side=s)
            continue
        targets[s] = targets[s] - error
    if not (yield from go_both(goals(here := {s: p.pose(s)[:2].copy() for s in sides}, .035), 4)):
        return False
    if not (yield from go_both(goals(targets, .035), 6)):
        return False
    if not (yield from go_both(goals(targets, .004), 5, .005)):
        return False
    extent = line
    travelled, progress, missing = 0., 0., 0
    previous_poses = {s: p.pose(s)[:2].copy() for s in sides}
    stalls = 0
    for it in range(45):
        if p._runway() <= p.reserve + 4:
            break
        diag = {}
        measured = fresh_edge(p, line, extent, diag)
        if measured is None:
            p.tracker.event("ruler_edge_missing", it=it, **diag)
            missing += 1
            if missing >= 3:
                p.tracker.event("ruler_observation_lost", it=it)
                break
        else:
            missing = 0
            line = measured
            centre = geom.map_points(fixed_H, line["centre"][None])[0]
            progress = float((centre - origin) @ push_dir)
            p.tracker.event("ruler_motion", it=it, progress=round(progress, 4),
                            centre_px=np.round(line["centre"], 1), length_px=round(line["length"], 1),
                            travelled=round(travelled, 4))
        if it % 4 == 0:
            p.save_debug_frame(f"push{it:02d}")
        cubes, _ = p.see_cubes(p.push_side)
        metrics = p.current_metrics(cubes) if len(cubes) == 3 else None
        if metrics is not None:
            p.tracker.event("ruler_blocks", max_dev=round(metrics["max_dev"], 4),
                            max_axis=round(metrics["max_axis"], 2))
        if (progress >= wanted and travelled >= .6 * progress) or travelled >= wanted + .075:
            break
        if missing:
            yield p._action({})
            continue
        ends = geom.map_points(fixed_H, np.array([line["p0"], line["p1"]]))
        ends = sorted(ends, key=lambda xy: xy[0])
        skew = float((ends[1] - ends[0]) @ push_dir)
        cmd = {}
        for sign, s in zip((1., -1.), sides):
            step = float(np.clip(.006 + sign * .15 * skew, .002, .010))
            cur = p.pose(s)
            cmd[s] = np.array([*(cur[:2] + step * push_dir), p.z_contact[s] + .004, *p.qdown[s]])
        p.hold.update(cmd)
        yield p._action(cmd)
        movement = sum(np.linalg.norm(p.pose(s)[:2] - previous_poses[s]) for s in sides) / 2
        stalls = stalls + 1 if movement < .0008 else 0
        travelled += movement
        previous_poses = {s: p.pose(s)[:2].copy() for s in sides}
        if stalls >= 4:
            p.tracker.event("ruler_abort", why="arms_stalled")
            break
    p.save_debug_frame("push_end")
    p.tracker.event("ruler_contact_evidence", progress=round(progress, 4), travelled=round(travelled, 4))
    back = {s: p.pose(s)[:2] - RETREAT * push_dir for s in sides}
    reached = yield from go_both(goals(back, .004), 3)
    p.tracker.event("ruler_retreat", reached=bool(reached), poses={s: np.round(p.pose(s)[:3], 4) for s in sides})
    return False
