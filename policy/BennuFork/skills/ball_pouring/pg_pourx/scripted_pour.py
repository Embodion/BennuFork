import math
import numpy as np
from pg_agent.controller import ActionError
from pg_agent.rigid import rotation
from . import geometry as G

DEFAULTS=dict(neck_height=0.165,
              pregrasp_back=0.06,
              lift=0.12,
              mouth_clearance=0.02,
              lip_inset=0.012,lip_inset_right=0.020,
              lip_correct=1.0,lip_correct_y=1.0,lip_correct_max=0.05,lip_correct_step=0.012,lip_correct_deadband=0.006,
              pour_true_tilt=108.,pour_true_tilt_hi=115.,pour_true_tilt_max=13,pour_tilt_cap=125.,finish_decisions=2,pour_clearance=0.02,lip_target_offset=0.013,lip_target_offset_right=-1.,lip_target_y_left=0.,lip_target_y_right=0.,
              pin_tilt=95.,tilt_max=150.,tilt_step=10.,flow_threshold=0.02,residual_target=0.08,max_pour_decisions=16,
              pivot_max=85.,carry_bottom_clearance=0.04,fast_raise=1,
              transport_tolerance=0.012,pose_tolerance=0.008,angle_tolerance=4.,slip_tolerance=0.006,
              lag_left=8.,lag_right=15.,taper_left=1.,taper_right=1.,y_bias_left=0.003,y_bias_right=-0.002,
              drop_opening=0.010,
              max_wrist_tilt=125.,
              pour_max_move=0.015,pour_max_rot=6.,pour_hold_tol=0.008,pour_hold_ang=4.,relation_alpha=0.5,relation_max_step=4.,
              via_row=1,fast_rot=6.,fast_right=1,grasp_pitch=0.,pregrasp_patience=4,tilt_stall=3,unpivot_step=45.,transport_step=0.01,lift_step=0.01,tilt_rot_step=0.,tilt_jump_hold=0.,tilt_jump_m=0.03,stall_right=0,right_rot=0.,tilt_stall_go=0)

class ScriptedPour:
    def __init__(self,cfg,shape=None,table_z=None):
        self.p={k:float(cfg.get(k,v)) if not isinstance(v,int) or isinstance(v,float) else cfg.get(k,v) for k,v in DEFAULTS.items()}
        self.p['max_pour_decisions']=int(self.p['max_pour_decisions']);self.last_residual=None
        self.shape=shape;self.table_z=table_z;self.reference=None
        self.stage='select';self.arm=None;self.sign=None;self.target=None;self.stage_calls=0;self.failure=None
        self.bottle_in_wrist=None;self.grasp_local_z=None;self.tilt=0.;self.pour_holds=0;self.events=[];self.bottle_z_at_close=None
        self.closure_relation=None;self.measured_relation=False
        self.measured_tilt=None;self.closed_tilt_holds=0
        self.lip_shift=np.zeros(2)
        self.finger_at_close=None
        self.force_arm=None;self.force_sign=None;self.via_done=False
        self.pause_after_lift=False;self.park_wrist=None

    def context(self):
        return dict(stage=self.stage,arm=self.arm,tilt=self.tilt,failure=self.failure,events=self.events[-12:],
                    grasp_local_z=self.grasp_local_z,stage_calls=self.stage_calls,measured_relation=self.measured_relation,
                    lip_shift=[round(float(v),4) for v in self.lip_shift])

    def relation_for(self, stage, tilt):
        """Bottle-in-wrist transform to plan with (the closure-time estimate, refined by the wrist tracker in VisualPour)."""
        return self.bottle_in_wrist

    def _go_stalled(self,pose,step):
        """tilt_stall_go (ported from balls_f6b): the hand has not moved (<3 mm, <1 deg) for 3 decisions in raise/unpivot -> take the next waypoint."""
        if int(self.p['tilt_stall_go'])<=0:return False
        lp=getattr(self,'_glast',None);self._glast=pose.copy()
        still=lp is not None and np.linalg.norm(pose[:3]-lp[:3])<0.003 and math.degrees(G.angle_between(pose[3:],lp[3:]))<1.
        self._gstill=(getattr(self,'_gstill',0)+1) if still else 0
        if self._gstill>=3:
            self._gstill=0;self.events.append(dict(go_stalled=self.stage,step=int(step)));return True
        return False

    def advance(self,stage,target=None):
        self.events.append(dict(stage=self.stage,to=stage));self.stage=stage;self.stage_calls=0
        self.target=None if target is None else np.asarray(target,float)

    def proposal(self, obs, step, initial, snap):
        if snap is None:
            raise ActionError('Scripted pouring needs an object estimate snapshot')
        state = obs['state']
        bottle = snap['objects']['bottle']
        cup = snap['objects']['cup']
        bpos = np.asarray(bottle['position'])
        bq = np.asarray(bottle['quaternion_wxyz'])
        cpos = np.asarray(cup['position'])
        cup_bb = np.asarray(cup['bbox'])
        cup_top = cpos[2] + cup_bb[:, 2].max()
        centre_local = np.asarray(cup.get('body_centre_local', [0.0, 0.0, 0.0]), float)
        cpos = cpos + rotation(cup['quaternion_wxyz']) @ np.r_[centre_local[:2], 0.0]
        if self.shape is None or self.table_z is None:
            raise ActionError('Bottle shape and table height must be set before pouring')
        shape = self.shape
        rim_above_table = cup_top - self.table_z
        use_ref = bool(self.reference) and self.bottle_in_wrist is not None
        measured = self.measured_relation and self.closure_relation is not None
        lag = 0.0 if use_ref or measured else float(self.p['lag_' + (self.arm or 'left')])
        y_bias = 0.0 if use_ref or measured else float(self.p['y_bias_' + (self.arm or 'left')])

        def mouth_target(tilt):
            """Bottle pose whose REAL pouring lip (after sagging about the grasp point and slipping y_bias) sits lip_inset on the
                body side of the cup centre, mouth_clearance above the rim. The sag is largest right after pinning (~95-115 deg) and
                vanishes once the shoulder seats against the fingers (~125+), so the compensation tapers to zero over 30 deg."""
            taper = float(self.p['taper_' + (self.arm or 'left')])
            lag_eff = lag * (1.0 - taper * max(0.0, min(1.0, (tilt - self.p['pin_tilt'] - 15.0) / 40.0)))
            real_tilt = min(tilt + lag_eff, float(self.p['max_wrist_tilt']))
            q_real = G.axis_angle_quaternion([0, 1, 0], self.sign * math.radians(real_tilt))
            axis = rotation(q_real)[:, 2]
            down = np.array([0, 0, -1.0])
            perp = down - axis * np.dot(down, axis)
            n = np.linalg.norm(perp)
            lip_off = perp / n * shape['lip'] if n > 1e-06 else np.zeros(3)
            base_clear = self.p['pour_clearance'] if self.stage in ('tilt', 'pour') else self.p['mouth_clearance']
            clearance = G.mouth_height_above_rim(tilt, rim_above_table, shape, base_clear - (0.012 if use_ref else 0.0))
            inset = float(self.p['lip_inset_right']) if self.arm == 'right' and (not use_ref) and (not measured) else float(self.p['lip_inset'])
            p, q, g = G.pour_bottle_pose(aim_point(), cup_top, self.grasp_local_z, real_tilt, self.sign, clearance, -inset, shape)
            desired = p + rotation(q) @ G.mouth_local(shape) - lip_off
            if lag_eff > 1e-06:
                sag = rotation(G.axis_angle_quaternion([0, 1, 0], -self.sign * math.radians(lag_eff)))
                real_mouth = g + sag @ (desired - g)
                p = p + (desired - real_mouth)
            else:
                p = p - lip_off
            p = p - np.array([0.0, y_bias, 0.0])
            if self.stage in ('tilt', 'pour', 'right'):
                p = p + np.array([0.0, 0.0, float(getattr(self, 'contact_dz', 0.0))])
            if (use_ref or measured) and self.stage in ('tilt', 'pour'):
                closure = self.closure_relation if measured else self.bottle_in_wrist
                for _ in range(12):
                    w = G.wrist_for_bottle(np.r_[p, q], self.relation_for(self.stage, tilt))
                    implied = G.tilt_angle_degrees(G.quaternion(rotation(w[3:]) @ rotation(closure[3:])))
                    if implied <= float(self.p['max_wrist_tilt']) + 3.0:
                        break
                    tilt -= 2.5
                    p, q, g = G.pour_bottle_pose(aim_point(), cup_top, self.grasp_local_z, tilt, self.sign, clearance, -inset, shape)
                    p = p - lip_off
            return (p, q, g)

        def believed_lip():
            """World position of the pouring lip (lowest point of the mouth rim) as the controller believes it."""
            axis = rotation(bq)[:, 2]
            mouth = bpos + rotation(bq) @ G.mouth_local(shape)
            down = np.array([0, 0, -1.0])
            perp = down - axis * np.dot(down, axis)
            n = np.linalg.norm(perp)
            return mouth + (perp / n * shape['lip'] if n > 1e-06 else np.zeros(3))

        def update_lip_shift(aim_xy):
            """Closed loop: the plant is 'commanded aim point A -> lip lands at A + bias'; measuring the lip gives the bias,
                and the aim must move by -(lip - cup centre). Error is taken against the FIXED cup centre, not the moving aim."""
            if not self.measured_relation:
                return
            off = float(self.p['lip_target_offset_right']) if self.arm == 'right' and self.p['lip_target_offset_right'] >= 0 else float(self.p['lip_target_offset'])
            ty = float(self.p['lip_target_y_' + (self.arm or 'left')])
            target = np.asarray(aim_xy, float)[:2] + np.array([-self.sign * off, ty])
            err = believed_lip()[:2] - target
            err = err * np.array([1.0, float(self.p['lip_correct_y'])])
            if np.linalg.norm(err) < self.p['lip_correct_deadband']:
                return
            want = np.clip(self.lip_shift - self.p['lip_correct'] * err, -self.p['lip_correct_max'], self.p['lip_correct_max'])
            delta = want - self.lip_shift
            step = float(self.p['lip_correct_step'])
            if np.linalg.norm(delta) > step:
                delta = delta / np.linalg.norm(delta) * step
            self.lip_shift = self.lip_shift + delta
            self.events.append(dict(lip_correct=[round(float(v), 4) for v in self.lip_shift], lip_err=[round(float(v), 4) for v in err]))

        def aim_point():
            return np.r_[cpos[:2] + self.lip_shift, cpos[2]]

        def carry_g_z():
            return cup_top + self.p['carry_bottom_clearance'] + shape['bottom'] + self.grasp_local_z

        def carry_pose():
            g = np.array([cpos[0] - self.sign * 0.025 + self.lip_shift[0], cpos[1] + self.lip_shift[1], carry_g_z()])
            return (g - np.array([0, 0, self.grasp_local_z]), np.array([1.0, 0, 0, 0]))
        if self.stage == 'select':
            if self.force_arm:
                self.arm = self.force_arm
            else:
                self.arm = 'left' if bpos[0] < 0 else 'right'
            self.sign = self.force_sign if self.force_sign else +1 if self.arm == 'left' else -1
            self.grasp_local_z = (self.p['neck_height'] if shape.get('neck') is None else float(shape['neck'])) - shape['bottom']
            self.events.append(dict(select=self.arm, bottle=bpos.round(4).tolist(), cup=cpos.round(4).tolist(), cup_top=round(cup_top, 4)))
            self.advance('pregrasp')
        arm = self.arm
        pose = np.asarray(state[arm + '_ee_pose'])
        q_grasp = G.grasp_frame(None)
        pitch = float(self.p['grasp_pitch'])
        if abs(pitch) > 1e-06:
            q_grasp = G.quat_multiply(G.axis_angle_quaternion([1, 0, 0], -math.radians(pitch)), q_grasp)
        app = rotation(q_grasp)[:, 0]
        fingers = snap.get('measured_grippers', {}).get(arm, {}).get('measured_finger_joint_positions')
        self.stage_calls += 1
        limit = 40 if self.stage == 'pour' else 14
        if self.stage_calls > limit and self.stage not in ('done', 'failed', 'waitlift', 'topark'):
            self.failure = f'Stage {self.stage} did not converge'
            nxt = dict(pivot='right', tilt='right', pour='right', right='raise', raise_='unpivot', unpivot='done').get('raise_' if self.stage == 'raise' else self.stage)
            if int(float(self.p.get('stall_right', 0))) and nxt:
                self.events.append(dict(stall_next=nxt, stage=self.stage, step=step))
                self.advance(nxt)
            else:
                self.advance('failed')
        base = dict(arm=arm, steps=10, tags=['scripted_pour'])

        def wrist_target_from_bottle(bottle_pose, stage=None, tilt=None):
            rel = self.relation_for(stage or self.stage, self.tilt if tilt is None else tilt)
            return G.wrist_for_bottle(bottle_pose, rel)

        def command(target, phase, gripper=None, steps=None, translation_step=None, gentle=None):
            gentle = self.stage == 'pour' and self.measured_relation if gentle is None else gentle
            delta = np.asarray(target[:3]) - pose[:3]
            n = np.linalg.norm(delta)
            q1 = np.asarray(target[3:], float)
            ang = G.angle_between(pose[3:], q1)
            max_d = min(0.12, 23 * float(translation_step)) if translation_step is not None else 0.12
            rs = float(self.p['tilt_rot_step']) if float(self.p['tilt_rot_step']) > 0 and self.stage in ('tilt', 'pivot') else 0.0
            max_a = math.radians(min(45.0, 23 * rs)) if rs > 0 else math.radians(45)
            if rs > 0:
                max_d = min(max_d, 23 * 0.006)
            frac = min(1.0, max_d / n if n > 1e-09 else 1.0, max_a / ang if ang > 1e-09 else 1.0)
            if gentle and self.p['pour_max_move'] > 0:
                frac = min(frac, self.p['pour_max_move'] / n if n > 1e-09 else 1.0, math.radians(self.p['pour_max_rot']) / ang if ang > 1e-09 else 1.0)
            if frac < 1.0:
                from pg_agent.controller import slerp
                delta = delta * frac
                q1 = slerp(pose[3:], q1, frac)
            out = {**base, 'skill': 'move_delta', 'phase': phase, 'delta_xyz': delta.tolist(), 'target_quaternion': [float(x) for x in q1], 'explanation': 'scripted stage ' + self.stage}
            if gripper is not None:
                out['gripper'] = float(gripper)
            if steps is not None:
                out['steps'] = int(steps)
            if translation_step is not None:
                out['executor'] = dict(translation_step=float(translation_step))
            if float(self.p['fast_rot']) > 0 and (not gentle) and (self.stage in ('transport', 'topark') and float(self.p['transport_step']) >= 0.01 or (int(self.p['fast_right']) and self.stage in ('right', 'raise', 'unpivot'))):
                ex = out.setdefault('executor', {})
                ex['rotation_step_degrees'] = float(self.p['fast_rot'])
                ex.setdefault('translation_step', 0.012)
                if float(self.p['right_rot']) > 0 and self.stage in ('right', 'raise', 'unpivot'):
                    ex['rotation_step_degrees'] = max(1.0, float(self.p['right_rot']))
                out['steps'] = 1
            if float(self.p['tilt_rot_step']) > 0 and self.stage in ('tilt', 'pivot'):
                ex = out.setdefault('executor', {})
                ex['rotation_step_degrees'] = max(1.0, float(self.p['tilt_rot_step']))
                ex.setdefault('translation_step', 0.006)
            return out

        def reached(target, tol=None, ang=None):
            tol = self.p['pose_tolerance'] if tol is None else tol
            ang = self.p['angle_tolerance'] if ang is None else ang
            return np.linalg.norm(pose[:3] - target[:3]) < tol and math.degrees(G.angle_between(pose[3:], target[3:])) < ang
        grasp_point = bpos + rotation(bq) @ np.array([0, 0, self.grasp_local_z])
        for _ in range(4):
            if self.stage == 'pregrasp':
                if self.target is None:
                    tcp = grasp_point - self.p['pregrasp_back'] * app
                    self.target = np.r_[G.wrist_from_tcp(tcp, q_grasp), q_grasp]
                    cur = G.tcp_position(pose)
                    top = self.table_z + shape['length']
                    self._pre_way = [np.r_[G.wrist_from_tcp(np.array([tcp[0], tcp[1], max(cur[2], top + 0.05)]), q_grasp), q_grasp]] if top < cur[2] - 0.02 else []
                    if math.degrees(G.angle_between(pose[3:], q_grasp)) > 20.0:
                        mid = np.r_[pose[0], pose[1] + 0.15, pose[2] + 0.08]
                        self._pre_way = [np.r_[mid, q_grasp]] + self._pre_way
                if getattr(self, '_pre_way', None):
                    if not reached(self._pre_way[0], tol=0.015):
                        st = np.r_[getattr(self, '_pre_last', pose)]
                        moved = float(np.linalg.norm(pose[:3] - st[:3]))
                        self._pre_last = pose.copy()
                        self._pre_stall = getattr(self, '_pre_stall', 0) + 1 if moved < 0.003 else 0
                        if self._pre_stall < 3:
                            return command(self._pre_way[0], 'approach', gripper=1.0, steps=10, translation_step=0.012)
                    self._pre_way.pop(0)
                    self.stage_calls = 0
                if not reached(self.target):
                    d = float(np.linalg.norm(pose[:3] - self.target[:3]))
                    best = getattr(self, '_pg_best', None)
                    if best is None or d < best[0] - 0.004:
                        self._pg_best = (d, 0)
                    else:
                        self._pg_best = (best[0], best[1] + 1)
                    if self._pg_best[1] >= int(self.p['pregrasp_patience']):
                        self.failure = 'pregrasp stalled'
                        self.advance('failed')
                        continue
                    return command(self.target, 'approach', gripper=1.0, steps=10, translation_step=0.012)
                tcp = grasp_point.copy()
                self.advance('approach', np.r_[G.wrist_from_tcp(tcp, q_grasp), q_grasp])
            elif self.stage == 'approach':
                if not reached(self.target, tol=0.006):
                    return command(self.target, 'approach', gripper=1.0, steps=12)
                self.advance('close')
            elif self.stage == 'close':
                if self.bottle_z_at_close is None:
                    self.bottle_in_wrist = G.bottle_in_wrist(pose, np.r_[bpos, bq])
                    self.bottle_z_at_close = float(bpos[2])
                    return {**base, 'skill': 'gripper', 'phase': 'grasp', 'gripper': 0.0, 'steps': 15, 'explanation': 'close on neck'}
                self.finger_at_close = fingers
                self.events.append(dict(closed_fingers=fingers))
                self.bottle_in_wrist = G.bottle_in_wrist(pose, np.r_[bpos, bq])
                self.advance('lift', np.r_[pose[:3] + [0, 0, self.p['lift']], q_grasp])
            elif self.stage == 'lift':
                if not reached(self.target):
                    lp = getattr(self, '_llast', None)
                    self._llast = pose.copy()
                    rose = pose[2] - (self.target[2] - self.p['lift'])
                    if not (lp is not None and np.linalg.norm(pose[:3] - lp[:3]) < 0.003 and (rose > 0.6 * self.p['lift'])):
                        return command(self.target, 'lift', steps=10, translation_step=float(self.p['lift_step']))
                    self.events.append(dict(lift_accept=round(float(rose), 3)))
                rise = float(bpos[2]) - self.bottle_z_at_close
                self.events.append(dict(lift_bottle_rise=round(rise, 4)))
                self.bottle_in_wrist = G.bottle_in_wrist(pose, np.r_[bpos, bq])
                self.closure_relation = self.bottle_in_wrist.copy()
                if self.pause_after_lift:
                    self.advance('waitlift')
                    continue
                p0, q0 = carry_pose()
                self.advance('transport', wrist_target_from_bottle(np.r_[p0, q0]))
            elif self.stage == 'waitlift':
                if self.park_wrist is not None:
                    self.advance('topark', np.asarray(self.park_wrist, float))
                    continue
                if self.pause_after_lift:
                    return {**base, 'skill': 'hold', 'phase': 'hold', 'steps': 5, 'explanation': 'pre-grasped; waiting for the other arm'}
                self.advance('transport')
                continue
            elif self.stage == 'topark':
                if not reached(self.target, tol=0.02, ang=6.0):
                    moved = np.linalg.norm(pose[:3] - self._plast[:3]) if getattr(self, '_plast', None) is not None else 1.0
                    self._plast = pose.copy()
                    if moved > 0.002 or self.stage_calls < 3:
                        return command(self.target, 'carry', steps=12, translation_step=0.012)
                if self.pause_after_lift:
                    self.stage_calls = 0
                    return {**base, 'skill': 'hold', 'phase': 'hold', 'steps': 5, 'explanation': 'parked with the next bottle; waiting'}
                self.events.append(dict(parked_pre=int(step)))
                self.advance('transport')
                continue
            elif self.stage == 'transport':
                if int(self.p['via_row']) and (not self.via_done):
                    if getattr(self, '_via', None) is None:
                        p0, q0 = carry_pose()
                        w = wrist_target_from_bottle(np.r_[p0, q0])
                        via = pose.copy()
                        via[1] = w[1]
                        via[2] = max(pose[2], w[2])
                        self._via = via
                    if not reached(self._via, tol=self.p['transport_tolerance']):
                        return command(self._via, 'transport', steps=12, translation_step=0.012)
                    self.via_done = True
                p0, q0 = carry_pose()
                self.target = wrist_target_from_bottle(np.r_[p0, q0])
                if not reached(self.target, tol=self.p['transport_tolerance']):
                    return command(self.target, 'transport', steps=12, translation_step=float(self.p['transport_step']))
                self.tilt = 0.0
                self.advance('pivot')
            elif self.stage == 'pivot':
                tilt_now = G.tilt_angle_degrees(bq)
                if self.target is not None and (not reached(self.target, tol=0.012, ang=6.0)):
                    return command(self.target, 'tilt', steps=15)
                if self.tilt >= self.p['pivot_max'] - 1e-06:
                    self.advance('tilt')
                    continue
                self.tilt = min(self.p['pivot_max'], self.tilt + 45.0)
                p, q = G.pivot_bottle_pose(grasp_point, self.grasp_local_z, self.tilt, self.sign)
                self.target = wrist_target_from_bottle(np.r_[p, q])
                self.events.append(dict(pivot_cmd=self.tilt, bottle_tilt_measured=round(tilt_now, 1)))
                return command(self.target, 'tilt', steps=15)
            elif self.stage == 'tilt':
                if self.target is not None and (not reached(self.target, tol=0.012, ang=5.0)):
                    moved = np.linalg.norm(pose[:3] - self._last_pose[:3]) if getattr(self, '_last_pose', None) is not None else 1.0
                    self._stall = getattr(self, '_stall', 0) + 1 if moved < 0.003 else 0
                    self._last_pose = pose.copy()
                    far_ok = int(float(self.p.get('stall_right', 0))) and self._stall >= int(self.p['tilt_stall']) + 1
                    go = int(self.p['tilt_stall_go']) > 0 and self._stall >= int(self.p['tilt_stall_go'])
                    if go:
                        self.contact_dz = max(0.0, float(pose[2] - self.target[2]))
                        self.tilt = self.p['pin_tilt']
                        self.events.append(dict(stall_go=int(step), dz=round(self.contact_dz, 3), residual=round(float(np.linalg.norm(pose[:3] - self.target[:3])), 3)))
                    elif not (self._stall >= int(self.p['tilt_stall']) and np.linalg.norm(pose[:3] - self.target[:3]) < 0.025 and (math.degrees(G.angle_between(pose[3:], self.target[3:])) < 12.0)) and (not far_ok):
                        return command(self.target, 'tilt', steps=12, translation_step=0.008)
                    self.events.append(dict(stall_accept=True, residual=float(np.linalg.norm(pose[:3] - self.target[:3]))))
                if self.tilt >= self.p['pin_tilt'] - 1e-06:
                    self.pour_holds = 0
                    self.last_residual = None
                    self.lip_shift = np.zeros(2)
                    self.advance('pour')
                    continue
                update_lip_shift(cpos)
                self.tilt = self.p['pin_tilt']
                p, q, _ = mouth_target(self.tilt)
                self.target = wrist_target_from_bottle(np.r_[p, q])
                self.events.append(dict(pin_cmd=self.tilt, bottle_tilt_measured=round(G.tilt_angle_degrees(bq), 1)))
                return command(self.target, 'tilt', steps=12, translation_step=0.008)
            elif self.stage == 'pour':
                fluid = snap.get('fluid') or {}
                total = max(1, fluid.get('total', 1))
                if 'in_bottle' in fluid:
                    residual = fluid['in_bottle'] / total
                    flowing = self.last_residual is not None and self.last_residual - residual >= self.p['flow_threshold']
                    self.events.append(dict(pour=self.pour_holds, tilt=self.tilt, residual=round(residual, 3), in_cup=round(fluid.get('in_cup', 0) / total, 3), elsewhere=round(fluid.get('elsewhere', 0) / total, 3), measured_tilt=round(G.tilt_angle_degrees(bq), 1), flowing=flowing))
                    self.last_residual = residual
                    self.pour_holds += 1
                    if residual <= self.p['residual_target']:
                        self.advance('right')
                        continue
                    if self.pour_holds > self.p['max_pour_decisions']:
                        self.failure = 'Liquid did not leave the bottle in time'
                        self.advance('right')
                        continue
                    if self.target is not None and (not reached(self.target, tol=0.012, ang=5.0)):
                        return command(self.target, 'pour', steps=10)
                    if flowing or self.tilt >= self.p['tilt_max'] - 1e-06:
                        update_lip_shift(cpos)
                        p, q, _ = mouth_target(self.tilt)
                        self.target = wrist_target_from_bottle(np.r_[p, q])
                        if not reached(self.target, tol=0.006, ang=3.0):
                            return command(self.target, 'pour', steps=10)
                        return {**base, 'skill': 'hold', 'phase': 'pour', 'steps': 10, 'explanation': 'liquid flowing; hold'}
                    self.tilt = min(self.p['tilt_max'], self.tilt + self.p['tilt_step'])
                    p, q, _ = mouth_target(self.tilt)
                    self.target = wrist_target_from_bottle(np.r_[p, q])
                    return command(self.target, 'pour', steps=8)
                measured = self.measured_relation and self.measured_tilt is not None
                if measured:
                    self.closed_tilt_holds = self.closed_tilt_holds + 1 if self.measured_tilt >= self.p['pour_true_tilt'] else self.closed_tilt_holds
                    self.events.append(dict(pour=self.pour_holds, true_tilt=round(self.measured_tilt, 1), holds=self.closed_tilt_holds, closed_loop=True))
                    if self.closed_tilt_holds >= self.p['pour_true_tilt_max']:
                        if getattr(self, '_finish', 0) < int(self.p['finish_decisions']):
                            self._finish = getattr(self, '_finish', 0) + 1
                            self.tilt = self.p['pour_tilt_cap']
                            update_lip_shift(cpos)
                            p, q, _ = mouth_target(self.tilt)
                            self.target = wrist_target_from_bottle(np.r_[p, q])
                            self.pour_holds += 1
                            self.events.append(dict(finish_tilt=self.tilt))
                            return command(self.target, 'pour', steps=10, gentle=False)
                        self.advance('right')
                        continue
                    if self.p['pour_max_move'] > 0 and getattr(self, '_finish', 0) == 0 and (self.target is not None) and (getattr(self, '_pending', 0) < 2) and (not reached(self.target, tol=self.p['pour_hold_tol'], ang=self.p['pour_hold_ang'])):
                        self._pending = getattr(self, '_pending', 0) + 1
                        p, q, _ = mouth_target(self.tilt)
                        self.target = wrist_target_from_bottle(np.r_[p, q])
                        self.pour_holds += 1
                        self.events.append(dict(pending=self._pending))
                        return command(self.target, 'pour', steps=10)
                    self._pending = 0
                    if getattr(self, '_finish', 0) == 0 and self.measured_tilt > self.p['pour_true_tilt_hi'] + 3.0 and (self.tilt > self.p['pin_tilt'] + 10.0):
                        self.tilt = max(self.p['pin_tilt'] + 10.0, self.tilt - 5.0)
                        update_lip_shift(cpos)
                        p, q, _ = mouth_target(self.tilt)
                        self.target = wrist_target_from_bottle(np.r_[p, q])
                        self.pour_holds += 1
                        return command(self.target, 'pour', steps=8)
                    if self.measured_tilt < self.p['pour_true_tilt']:
                        self.tilt = min(self.p['pour_tilt_cap'], self.tilt + (self.p['tilt_step'] if self.measured_tilt < self.p['pour_true_tilt'] - 8.0 else 5.0))
                        update_lip_shift(cpos)
                        p, q, _ = mouth_target(self.tilt)
                        self.target = wrist_target_from_bottle(np.r_[p, q])
                        self.pour_holds += 1
                        return command(self.target, 'pour', steps=8)
                    update_lip_shift(cpos)
                    p, q, _ = mouth_target(self.tilt)
                    self.target = wrist_target_from_bottle(np.r_[p, q])
                    if not reached(self.target, tol=self.p['pour_hold_tol'], ang=self.p['pour_hold_ang']):
                        return command(self.target, 'pour', steps=10)
                    self.pour_holds += 1
                    return {**base, 'skill': 'hold', 'phase': 'pour', 'steps': 10, 'explanation': 'true tilt in the drain window; hold'}
                schedule = self.p.get('pour_schedule') or [(105.0, 0), (115.0, 5), (120.0, 3), (125.0, 1)]
                idx = min(self.pour_holds, len(schedule) - 1)
                if self.pour_holds >= sum((1 for _ in schedule)) + sum((n for _, n in schedule)):
                    self.advance('right')
                    continue
                if not hasattr(self, '_timed'):
                    self._timed = []
                    for tilt, holds in schedule:
                        self._timed += [tilt] + [None] * holds
                if self.pour_holds >= len(self._timed):
                    self.advance('right')
                    continue
                want = self._timed[self.pour_holds]
                self.pour_holds += 1
                if int(float(self.p.get('tilt_jump_hold', 0))):
                    tp = np.asarray(G.tcp_position(pose), float)
                    lj = getattr(self, '_jlast', None)
                    self._jlast = tp
                    if lj is not None and np.linalg.norm(tp[:2] - lj[:2]) > float(self.p.get('tilt_jump_m', 0.03)) and (not getattr(self, '_jheld', False)):
                        self._jheld = True
                        self.events.append(dict(tilt_jump=round(float(np.linalg.norm(tp[:2] - lj[:2])), 3), held_at=getattr(self, '_jgood_tilt', self.tilt)))
                    if getattr(self, '_jheld', False):
                        self.tilt = getattr(self, '_jgood_tilt', self.tilt)
                        want = None
                    else:
                        self._jgood_tilt = self.tilt
                self.events.append(dict(pour=self.pour_holds, tilt=self.tilt, timed=True, want=want))
                if want is None:
                    update_lip_shift(cpos)
                    p, q, _ = mouth_target(self.tilt)
                    self.target = wrist_target_from_bottle(np.r_[p, q])
                    if not reached(self.target, tol=0.006, ang=3.0):
                        return command(self.target, 'pour', steps=10)
                    return {**base, 'skill': 'hold', 'phase': 'pour', 'steps': 10, 'explanation': 'timed pour hold'}
                update_lip_shift(cpos)
                self.tilt = min(self.p['tilt_max'], want)
                p, q, _ = mouth_target(self.tilt)
                self.target = wrist_target_from_bottle(np.r_[p, q])
                return command(self.target, 'pour', steps=10)
            elif self.stage == 'right':
                if self.target is not None and (not reached(self.target, tol=0.015, ang=6.0)):
                    moved = np.linalg.norm(pose[:3] - self._rlast[:3]) + 0.05 * G.angle_between(pose[3:], self._rlast[3:]) if getattr(self, '_rlast', None) is not None else 1.0
                    self._rstall = getattr(self, '_rstall', 0) + 1 if moved < 0.003 else 0
                    self._rlast = pose.copy()
                    if self._rstall < 3:
                        return command(self.target, 'right', steps=15, translation_step=0.01)
                    self.events.append(dict(right_stall=int(step)))
                    self.advance('raise')
                    continue
                if self.tilt > 90.0 + 1e-06:
                    self.tilt = 90.0
                    p, q, _ = mouth_target(self.tilt)
                    self.target = wrist_target_from_bottle(np.r_[p, q])
                    return command(self.target, 'right', steps=15, translation_step=0.01)
                self.advance('raise')
            elif self.stage == 'raise':
                if int(float(self.p['fast_raise'])) and True:
                    if self.target is None:
                        g_up = grasp_point.copy()
                        g_up[2] = max(grasp_point[2], carry_g_z())
                        self.tilt = max(0.0, self.tilt - float(self.p['unpivot_step']))
                        p, q = G.pivot_bottle_pose(g_up, self.grasp_local_z, self.tilt, self.sign)
                        self.target = wrist_target_from_bottle(np.r_[p, q])
                    if not reached(self.target, tol=0.012, ang=6.0) and (not self._go_stalled(pose, step)):
                        return command(self.target, 'right', steps=15, translation_step=0.012)
                    self.advance('unpivot')
                    continue
                if self.target is None:
                    self.target = pose.copy()
                    self.target[2] += max(0.0, carry_g_z() - grasp_point[2])
                if not reached(self.target, tol=0.012):
                    return command(self.target, 'right', steps=12, translation_step=0.012)
                self.advance('unpivot')
            elif self.stage == 'unpivot':
                if self.target is not None and (not reached(self.target, tol=0.012, ang=6.0)) and (not self._go_stalled(pose, step)):
                    return command(self.target, 'right', steps=15)
                if self.tilt <= 1e-06:
                    self.advance('done')
                    continue
                self.tilt = max(0.0, self.tilt - float(self.p['unpivot_step']))
                p, q = G.pivot_bottle_pose(grasp_point, self.grasp_local_z, self.tilt, self.sign)
                self.target = wrist_target_from_bottle(np.r_[p, q])
                return command(self.target, 'right', steps=15)
            elif self.stage in ('done', 'failed'):
                return {**base, 'skill': 'hold', 'phase': 'done' if self.stage == 'done' else 'recover', 'steps': 25, 'explanation': self.failure or 'finished'}
            else:
                raise ActionError('Unknown stage ' + self.stage)
        raise ActionError('Scripted pour stage loop did not produce a command')
