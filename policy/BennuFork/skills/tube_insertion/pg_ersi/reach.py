"""Measured reach envelope of the arx_x5 arms, from archived executed motion.

Both arm bases sit at (+-0.30, -0.45) on the table (public dual_x5 config).
Over 7052 archived top-down wrist commands, every command further than
0.465 m from the base axis stalled, and above z=1.01 the boundary drops to
about 0.455 m. Over the held upright phases, every episode whose wrist came
within 0.16 m of its base axis failed in a fold (IK produced no motion or a
branch jump), while 0.18 m and beyond always executed. These are empirical
bounds on executed motion, not a kinematic model of the simulator.
"""
import numpy as np
from .controller import ActionError,switch

ARM_BASE_XY={'left':np.array([-.30,-.45]),'right':np.array([.30,-.45])}
TOP_DOWN_R_MAX=.462
GRASP_R_MAX=.454
SWING_R_MAX=.440
SWING_R_TARGET=.420
VIEW_R_MAX=.460
CORRIDOR_APPROACH_MARGIN=.03
VIEW_LOWER_R=.455
FOLD_R_MIN=.175
STAGE_R_MIN=.19
STAGE_R_MIN_OUTER=.24
GRASP_DISTANCE=.09
MIN_GRASP_DISTANCE=.077
MAX_STAGING_M=.12
RACK_CLEAR_M=.03


def radial(arm,xy):
    return float(np.linalg.norm(np.asarray(xy,dtype=float)[:2]-ARM_BASE_XY[arm]))


def clip_radial(arm,xy,r_max=VIEW_R_MAX):
    """xy pulled in along the base radial to r_max when it lies beyond it."""
    p=np.asarray(xy,dtype=float)[:2];d=p-ARM_BASE_XY[arm];r=float(np.linalg.norm(d))
    if r<=r_max or r<1e-9:return p.tolist()
    return (ARM_BASE_XY[arm]+d*(r_max/r)).tolist()


MAX_LEAN_DEG=15.
LEAN_STEPS_DEG=(0.,5.,10.,15.)
TCP_OFFSET_M=.145


def lean_wrist_radius(arm,tcp_xy,lean_deg):
    """Horizontal wrist radius when the top-down approach leans outward by lean_deg.

    The gripper x axis (pointing down at the grasp) is tilted toward the
    outward radial, so the wrist, 14.5 cm behind the TCP along -x, moves
    toward the base: r_wrist = r_tcp - 0.145 sin(lean).
    """
    return radial(arm,tcp_xy)-TCP_OFFSET_M*float(np.sin(np.radians(lean_deg)))


def grasp_plan_for_reach(arm,tip,axis,r_max=GRASP_R_MAX,nominal=None,minimum=None):
    """Grasp distance in [MIN, nominal] and outward lean (deg) whose WRIST lies within reach."""
    nominal=GRASP_DISTANCE if nominal is None else float(nominal)
    minimum=MIN_GRASP_DISTANCE if minimum is None else float(minimum)
    tip=np.asarray(tip,dtype=float)[:2];a=np.asarray(axis,dtype=float)[:2]
    n=np.linalg.norm(a)
    if n<1e-9:raise ActionError('Grasp reach needs a horizontal tube axis')
    a=a/n
    for lean in LEAN_STEPS_DEG:
        for d in np.arange(nominal,minimum-1e-9,-.001):
            r=lean_wrist_radius(arm,tip+d*a,lean)
            if r<=r_max:return float(round(d,3)),float(lean),r
    if switch('far_lean'):
        for lean in (17.5,19.5):
            for d in np.arange(nominal,minimum-1e-9,-.001):
                r=lean_wrist_radius(arm,tip+d*a,lean)
                if r<=r_max:
                    print(f'[f7a far_lean] {arm} grasp distance {d:.3f} lean {lean} wrist radius {r:.3f}',flush=True)
                    return float(round(d,3)),float(lean),r
    raise ActionError(f'Tube beyond top-down reach of the {arm} arm '
                      f'(grasp radius {radial(arm,tip+minimum*a):.3f} m > {r_max} m even with a {MAX_LEAN_DEG:.0f} deg lean)')


def grasp_distance_for_reach(arm,tip,axis,r_max=GRASP_R_MAX):
    """Compatibility wrapper: (distance, wrist_radius) of the reach plan."""
    d,lean,r=grasp_plan_for_reach(arm,tip,axis,r_max)
    return d,r


def lean_rotation(arm,tcp_xy,gripper_rotation,lean_deg):
    """Rotation matrix of the gripper leaned outward about the TCP by lean_deg."""
    R=np.asarray(gripper_rotation,dtype=float)
    if abs(lean_deg)<1e-9:return R
    out=np.asarray(tcp_xy,dtype=float)[:2]-ARM_BASE_XY[arm];n=np.linalg.norm(out)
    if n<1e-9:return R
    out=np.r_[out/n,0.];x=R[:,0];k=np.cross(x,out);kn=np.linalg.norm(k)
    if kn<1e-9:return R
    k=k/kn;t=np.radians(lean_deg);K=np.array([[0,-k[2],k[1]],[k[2],0,-k[0]],[-k[1],k[0],0]])
    return (np.eye(3)+np.sin(t)*K+(1-np.cos(t))*K@K)@R


def corridor_offset_for_reach(arm,pre_xy,side,offset,r_max=VIEW_R_MAX,approach_margin=CORRIDOR_APPROACH_MARGIN):
    """Largest outboard corridor offset (<= offset) that stays inside the viewing reach.

    The corridor is traversed from the robot side and left again as soon as
    the wrist is within approach_margin of the pregrasp y, so the point that
    must be reachable is that early exit, not the full pregrasp y.
    """
    pre=np.asarray(pre_xy,dtype=float)[:2]
    for o in np.arange(offset,-1e-9,-.005):
        if radial(arm,pre+[side*o,-approach_margin])<=r_max:return float(o)
    return 0.


def rack_footprint(rack_holes,margin=RACK_CLEAR_M):
    holes=np.asarray(rack_holes,dtype=float)[:,:2]
    return holes.min(axis=0)-margin,holes.max(axis=0)+margin


def segment_clear_of_box(p,q,lo,hi,radius=.017,samples=16):
    for t in np.linspace(0,1,samples):
        x=p+(q-p)*t
        if np.all(x>lo-radius) and np.all(x<hi+radius):return False
    return True


def swing_wrist_offsets(axis_xy,target_yaw,tcp_offset=.145,samples=25):
    """Horizontal wrist offsets (wrist - tcp) along the sequential swing then yaw arc."""
    a=np.asarray(axis_xy,dtype=float)[:2];n=np.linalg.norm(a)
    if n<1e-9:return []
    a=a/n;bearing=float(np.arctan2(a[1],a[0]))
    delta=(target_yaw-bearing+np.pi)%(2*np.pi)-np.pi
    psis=bearing+np.linspace(0,1,samples)*delta
    return [-tcp_offset*np.array([np.cos(p),np.sin(p)]) for p in psis]


def staging_translation(arm,tcp_xy,wrist_offsets,rack_holes=None,axis_xy=None,
                        r_min=STAGE_R_MIN,trigger=FOLD_R_MIN,max_m=MAX_STAGING_M,
                        swing_r_max=SWING_R_MAX,swing_r_target=SWING_R_TARGET):
    """Horizontal translation of the held, still horizontal tube before the upright rotation.

    Two measured limits bound where the rotation may start. Fold: wrist_offsets
    are the horizontal (wrist - tcp) vectors the rotation passes through; every
    point must stay at least r_min from the base axis, and moving the tube
    toward the rack (+y) monotonically increases those radii. Extension: a
    rotation started with the grasp centre beyond swing_r_max is executed
    near the arm's singular reach and jumps; the tube is first pulled in
    along the base radial to swing_r_target. The lying tube (axis_xy, tip
    9 cm behind, cap 5 cm ahead) must stay clear of the rack footprint.
    Returns (dxy, context).
    """
    tcp=np.asarray(tcp_xy,dtype=float)[:2];offsets=[np.asarray(o,dtype=float)[:2] for o in wrist_offsets]
    r_tcp=radial(arm,tcp)
    if r_tcp>swing_r_max:
        inward=(ARM_BASE_XY[arm]-tcp)/r_tcp;d=min(r_tcp-swing_r_target,max_m)
        return inward*d,dict(tcp_radius_m=r_tcp,required=True,case='extension',translation_m=float(d),staged_tcp_radius_m=r_tcp-d)
    if not offsets:return np.zeros(2),dict(reason='no rotation path',required=False)
    def arc_min(dy):
        s=tcp+[0,dy];return min(radial(arm,s+o) for o in offsets)
    r0=arc_min(0.)
    if r0>=trigger:return np.zeros(2),dict(arc_min_radius_m=r0,tcp_radius_m=r_tcp,required=False)
    box=rack_footprint(rack_holes) if rack_holes is not None else None
    a=None
    if axis_xy is not None:
        a=np.asarray(axis_xy,dtype=float)[:2];a=a/np.linalg.norm(a) if np.linalg.norm(a)>1e-9 else None
    chosen=0.;limited=None
    for dy in np.arange(.005,max_m+1e-9,.005):
        s=tcp+[0,dy]
        if box is not None and a is not None and not segment_clear_of_box(s-.09*a,s+.05*a,*box):
            limited='rack_footprint';break
        if radial(arm,s)>swing_r_target:
            limited='swing_reach';break
        chosen=float(dy)
        if arc_min(dy)>=r_min:break
    else:limited='max_staging'
    return np.array([0.,chosen]),dict(arc_min_radius_m=r0,tcp_radius_m=r_tcp,required=True,case='fold',staged_arc_min_radius_m=arc_min(chosen),
        translation_m=chosen,limited_by=limited)
