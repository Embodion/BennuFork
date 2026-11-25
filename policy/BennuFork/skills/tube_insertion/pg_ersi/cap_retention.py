"""Current wrist cap-top ellipse stability under changing side illumination."""
import cv2
import numpy as np
from .controller import ActionError


DEFAULT_CAP_CENTER=(320.,205.)
UNIFORM_SEED_ROWS=(205,165,130,240)


def cap_component(rgb,near=None,method='uniform',expected=None,max_residual=.13):
    """Fit the held cap top."""
    if rgb.shape[:2]!=(480,640):raise ActionError('Cap top needs original wrist RGB')
    known=expected if expected is not None else near
    anchor=np.array(known if known is not None else DEFAULT_CAP_CENTER,dtype=float)
    if method=='uniform':
        centres=[anchor]+[(320,r) for r in UNIFORM_SEED_ROWS if abs(r-anchor[1])>25]
        failure=None
        for cx,cy in centres:
            cx,cy=int(round(cx)),int(round(cy))
            window=rgb[max(0,cy-20):cy+20,max(0,cx-30):cx+30]
            if window.size==0:continue
            colour=np.median(window.reshape(-1,3),axis=0)
            mask=(np.linalg.norm(rgb.astype(float)-colour,axis=2)<24).astype('uint8')*255
            mask=cv2.morphologyEx(mask,cv2.MORPH_OPEN,np.ones((3,3),np.uint8))
            try:return cap_from_mask(mask,near,method,known,max_residual)
            except ActionError as exc:failure=exc
        raise failure or ActionError('Wrist cap top missing or ambiguous')
    elif method=='warm_silhouette':
        mask=cv2.inRange(cv2.cvtColor(rgb,cv2.COLOR_RGB2HSV),np.array([8,100,170]),np.array([30,255,255]))
        mask=cv2.morphologyEx(mask,cv2.MORPH_CLOSE,np.ones((3,3),np.uint8))
    elif method=='dark_warm':
        mask=cv2.inRange(cv2.cvtColor(rgb,cv2.COLOR_RGB2HSV),np.array([5,140,90]),np.array([25,255,255]))
        mask=cv2.morphologyEx(mask,cv2.MORPH_CLOSE,np.ones((3,3),np.uint8))
    elif method=='pale_warm':
        mask=cv2.inRange(cv2.cvtColor(rgb,cv2.COLOR_RGB2HSV),np.array([8,50,205]),np.array([30,255,255]))
        mask=cv2.morphologyEx(mask,cv2.MORPH_CLOSE,np.ones((3,3),np.uint8))
    elif method=='warm_opened':
        mask=cv2.inRange(cv2.cvtColor(rgb,cv2.COLOR_RGB2HSV),np.array([8,100,170]),np.array([30,255,255]))
        mask=cv2.morphologyEx(mask,cv2.MORPH_CLOSE,np.ones((3,3),np.uint8))
        mask=cv2.morphologyEx(mask,cv2.MORPH_OPEN,np.ones((11,11),np.uint8))
    else:raise ValueError('Unknown cap material model')
    mask=cv2.morphologyEx(mask,cv2.MORPH_OPEN,np.ones((3,3),np.uint8))
    return cap_from_mask(mask,near,method,known,max_residual)


def cap_from_mask(mask,near=None,method='sam2',expected=None,max_residual=.13):
    known=expected if expected is not None else near
    anchor=np.array(known if known is not None else DEFAULT_CAP_CENTER,dtype=float)
    contours,_=cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE);options=[]
    for contour in contours:
        area=cv2.contourArea(contour)
        if len(contour)<20 or not 6000<area<65000:continue
        if method in ('warm_silhouette','dark_warm','sam2','warm_opened'):
            hull=np.zeros(mask.shape,np.uint8)
            cv2.drawContours(hull,[cv2.convexHull(contour)],-1,255,-1)
            contour=cv2.findContours(hull,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE)[0][0]
        upper=contour[contour[:,0,1]<=np.min(contour[:,0,1])+60]
        if len(upper)<30:continue
        center,axes,angle=cv2.fitEllipse(upper)
        if not 40<min(axes)<160 or not 130<max(axes)<280:continue
        if known is not None:
            if np.linalg.norm(np.array(center)-anchor)>80:continue
        elif abs(center[0]-320)>80 or not 60<=center[1]<=300:continue
        if near is not None and np.linalg.norm(np.array(center)-near)>15:continue
        theta=np.deg2rad(angle);r=np.array([[np.cos(theta),-np.sin(theta)],[np.sin(theta),np.cos(theta)]])
        radius=np.linalg.norm(((upper[:,0,:]-center)@r)/(np.array(axes)/2),axis=1)
        residual=float(np.quantile(abs(radius-1),.95))
        if residual>(max(max_residual,.15) if method=='warm_opened' else max_residual):continue
        yy,xx=np.indices(mask.shape);local=np.stack([xx-center[0],yy-center[1]],axis=-1)@r
        interior=np.sum((local/(np.array(axes)*.45))**2,axis=-1)<1
        occupancy=float(np.mean(mask[interior]>0))
        if occupancy<.92 or (residual>.1 and occupancy<.98):continue
        half=np.sqrt((r*r)@((np.array(axes)/2)**2))
        options.append(dict(center=list(center),area=float(np.pi*np.prod(axes)/4),
            box=[float(center[0]-half[0]),float(center[1]-half[1]),float(half[0]*2),float(half[1]*2)],
            ellipse_axes=list(axes),ellipse_angle=float(angle),ellipse_residual=residual,feature='current_'+method+'_cap_top',
            color_occupancy=float(np.mean(mask[interior]>0))))
    if len(options)!=1:raise ActionError('Wrist cap top missing or ambiguous')
    return options[0]


class CapRetention:
    MATERIAL_MODELS=('uniform','warm_silhouette','dark_warm')
    FALLBACK_MODELS=('pale_warm','warm_opened')

    def __init__(self,rgb,expected=None):
        self.sam_base=None;self.sam_enrollment_attempted=False;self.sam_enrollment_error=None
        self.sam3_base=None;self.sam3_enrollment_error=None
        self.closure_base=None;self.rebased=False;self.expected=None if expected is None else [float(expected[0]),float(expected[1])]
        self.bases={};self.lazy=set();self.depth_ref=None
        for method in self.MATERIAL_MODELS:
            try:self.bases[method]=cap_component(rgb,method=method,expected=expected)
            except ActionError:pass
        if not self.bases:
            for method in self.MATERIAL_MODELS:
                try:self.bases[method]=cap_component(rgb,method=method,expected=expected,max_residual=.15);break
                except ActionError:pass
        if not self.bases:raise ActionError('Wrist cap top missing or ambiguous')
        self.method=next(iter(self.bases));self.base=self.bases[self.method]
        self.bases={m:b for m,b in self.bases.items() if self.compare(b,self.base)['supported']}

    def co_enroll(self,rgb,attempts):
        """While the primary model supports the frame, enroll any other material model that fits the same cap now (centre within 20 px)."""
        for method in self.MATERIAL_MODELS:
            if method in self.bases or method in attempts:continue
            try:current=cap_component(rgb,method=method,expected=self.base['center'])
            except ActionError:continue
            if float(np.linalg.norm(np.array(current['center'])-self.base['center']))<=20.:
                self.bases[method]=current;self.lazy.add(method)

    def rebase_at_confirmation(self,rgb):
        """Prefer a baseline taken after both lift checks, if it agrees with closure.

        The closure frame shows the cap resting on the table under the
        fingers; after the lifts the cap sits where it will stay for the rest
        of transport. The new baseline must match the closure geometry so a
        slip during the lifts cannot be enrolled as normal.
        """
        if self.sam_enrollment_attempted:return self
        try:fresh=CapRetention(rgb,expected=self.base['center'])
        except ActionError:return self
        agreeing={m:self.compare(b,self.base) for m,b in fresh.bases.items()}
        agreeing={m:a for m,a in agreeing.items() if a['supported']}
        if not agreeing:return self
        fresh.method=min(agreeing,key=lambda m:agreeing[m]['center_displacement_px']);fresh.base=fresh.bases[fresh.method]
        fresh.bases={m:b for m,b in fresh.bases.items() if fresh.compare(b,fresh.base)['supported']}
        fresh.lazy=set();fresh.closure_base=self.base;fresh.rebased=True
        return fresh

    def enroll_sam(self,rgb,observation_id):
        """Only called after both lift checks; never re-enroll after a failure."""
        if self.sam_enrollment_attempted:return
        self.sam_enrollment_attempted=True
        from .sam2_cap import infer
        try:
            result=infer(rgb,observation_id);top=cap_from_mask(result['mask'])
            if not self.compare(top,self.base)['supported']:raise ActionError('SAM2 enrollment disagrees with initial cap geometry')
            self.sam_base=dict(result,top=top)
        except ActionError as exc:self.sam_enrollment_error=str(exc)
        self.enroll_sam3(rgb,observation_id)

    def enroll_sam3(self,rgb,observation_id):
        """Text-prompted SAM3 baseline at the same confirmed frame (fallback only)."""
        from . import sam3_cap
        if not sam3_cap.available():return
        try:
            caps=sam3_cap.infer(rgb,observation_id)['caps']
            near=[c for c in caps if np.linalg.norm(np.array(c['center'])-self.base['center'])<40]
            if len(near)!=1:raise ActionError('SAM3 enrollment needs one cap near the enrolled cap')
            self.sam3_base=dict(near[0],top=cap_from_mask(near[0]['mask']))
        except ActionError as exc:self.sam3_enrollment_error=str(exc)

    DEPTH_NEAR_M=.02
    DEPTH_FAR_M=.03

    def set_depth_reference(self,depth):
        """Median wrist depth inside the enrolled cap ellipse; no-op without depth."""
        if depth is None:return
        d=np.asarray(depth,float);m=np.zeros(d.shape,np.uint8)
        c=self.base
        cv2.ellipse(m,tuple(int(round(v)) for v in c['center']),tuple(max(1,int(round(a*.45))) for a in c['ellipse_axes']),
                    float(c['ellipse_angle']),0,360,255,-1)
        v=d[(m>0)&(d>0)]
        if len(v)>=50 and .03<float(np.median(v))<.15:self.depth_ref=float(np.median(v))

    def depth_gated(self,rgb,depth):
        """Colour image with pixels outside the held cap's depth window set to neutral grey."""
        d=np.asarray(depth,float)
        keep=(d>0)&(d>self.depth_ref-self.DEPTH_NEAR_M)&(d<self.depth_ref+self.DEPTH_FAR_M)
        out=np.array(rgb,copy=True);out[~keep]=(128,128,128)
        return out

    def observe(self,rgb,observation_id=None,contact=False,allow_fallback=None,depth=None):
        if allow_fallback is None:allow_fallback=not contact
        result=self._observe(rgb,observation_id,contact)
        if result.get('supported') or not allow_fallback:return result
        for method in self.FALLBACK_MODELS:
            try:current=cap_component(rgb,np.array(self.base['center']),method=method,expected=self.base['center'])
            except ActionError:continue
            fallback=self.compare(current,self.base)
            if fallback['supported']:
                return dict(**fallback,method=method+'_fallback',enrolled_methods=list(self.bases),rejected_by_primary_chain=result)
        if depth is not None and self.depth_ref is not None:
            gated=self.depth_gated(rgb,depth)
            for method in (*self.MATERIAL_MODELS,*self.FALLBACK_MODELS):
                try:current=cap_component(gated,np.array(self.base['center']),method=method,expected=self.base['center'])
                except ActionError:continue
                verdict=self.compare(current,self.base)
                if verdict['supported']:
                    return dict(**verdict,method=method+'_depth_gated',enrolled_methods=list(self.bases),
                                depth_ref_m=self.depth_ref,rejected_by_primary_chain=result)
        return result

    def _observe(self,rgb,observation_id=None,contact=False):
        """contact=True: the tube is inside the rack and may deflect in the fingers.

        Under contact the cap top translates laterally without changing scale;
        axial slip changes the apparent diameter. The contact rule therefore
        keeps the whole-cap SAM2 consistency and the diameter bound, and
        widens only the lateral displacement bounds.
        """
        attempts={}
        for method,base in self.bases.items():
            try:current=cap_component(rgb,np.array(base['center']),method=method)
            except ActionError as exc:
                attempts[method]=dict(supported=False,reason=str(exc));continue
            result=self.compare(current,base)
            if method in self.lazy:
                result['supported'] &= float(np.linalg.norm(np.array(current['center'])-self.base['center']))<=20.
            else:
                result['supported'] &= self.compare(current,self.base)['supported']
            attempts[method]=result
            if result['supported']:
                self.co_enroll(rgb,attempts)
                return dict(**result,method=method,enrolled_methods=list(self.bases))
        for method in self.MATERIAL_MODELS:
            if method in self.bases:continue
            try:current=cap_component(rgb,np.array(self.base['center']),method=method,expected=self.base['center'])
            except ActionError as exc:
                attempts[method]=dict(supported=False,reason=str(exc));continue
            result=self.compare(current,self.base);attempts[method]=result
            if result['supported']:return dict(**result,method=method+'_unenrolled',enrolled_methods=list(self.bases))
        if self.sam_base is not None and observation_id is not None:
            from .sam2_cap import infer,metadata
            try:
                current=infer(rgb,observation_id);top=cap_from_mask(current['mask'])
                geometry=self.compare(top,self.base)
                distance=float(np.linalg.norm(np.array(current['center'])-self.sam_base['center']))
                ratio=current['area']/self.sam_base['area']
                dimensions=np.array(current['box'][2:])/self.sam_base['box'][2:]
                intersection=np.sum((current['mask']>0)&(self.sam_base['mask']>0))
                union=np.sum((current['mask']>0)|(self.sam_base['mask']>0));iou=float(intersection/max(1,union))
                supported=(distance<=12 and .7<=ratio<=1.3 and np.all((dimensions>.8)&(dimensions<1.2)) and iou>=.75
                    and geometry['center_displacement_px']<=12 and .8<geometry['diameter_ratio']<1.2
                    and geometry['apparent_plane_angle_change_degrees']<=10)
                method='sam2_full_cap';contact_compliant=False
                if (not supported and iou>=.75 and distance<=18 and geometry['center_displacement_px']<=2
                        and .97<geometry['diameter_ratio']<1.03 and geometry['apparent_plane_angle_change_degrees']<=3
                        and dimensions[0]>.95 and dimensions[0]<1.05 and dimensions[1]>=.6 and .6<=ratio<=1.3):
                    supported=True;method='sam2_full_cap_top_invariant'
                if not supported and contact:
                    contact_compliant=bool(distance<=20 and .7<=ratio<=1.3 and np.all((dimensions>.8)&(dimensions<1.2)) and iou>=.75
                        and geometry['center_displacement_px']<=24 and .9<geometry['diameter_ratio']<1.1
                        and geometry['apparent_plane_angle_change_degrees']<=12)
                    if contact_compliant:supported=True;method='sam2_full_cap_contact'
                sam2_result=dict(supported=bool(supported),method=method,contact_compliant=contact_compliant,current=metadata(current),
                    base=metadata({k:v for k,v in self.sam_base.items() if k!='top'}),
                    center_displacement_px=distance,area_ratio=ratio,dimension_ratios=dimensions.tolist(),
                    mask_iou=iou,top_geometry=geometry,requires_current_body_support=True,
                    limitation='Image-bound full-cap consistency; no new metric pose or visual timestamp')
                if supported or self.sam3_base is None or contact:return sam2_result
                attempts['sam2']=sam2_result
            except ActionError as exc:attempts['sam2']=dict(supported=False,reason=str(exc))
        if self.sam3_base is not None and observation_id is not None and not contact:
            from . import sam3_cap
            try:
                caps=sam3_cap.infer(rgb,observation_id)['caps']
                near=[c for c in caps if np.linalg.norm(np.array(c['center'])-self.sam3_base['center'])<40]
                if len(near)!=1:raise ActionError('SAM3 cap missing or ambiguous')
                c=near[0];base=self.sam3_base
                distance=float(np.linalg.norm(np.array(c['center'])-base['center']));ratio=c['area']/base['area']
                dimensions=np.array(c['box'][2:],float)/np.array(base['box'][2:],float)
                union=np.sum((c['mask']>0)|(base['mask']>0));iou=float(np.sum((c['mask']>0)&(base['mask']>0))/max(1,union))
                ok=bool(distance<=6 and .95<=ratio<=1.05 and np.all(np.abs(dimensions-1)<=.05) and iou>=.9)
                result=dict(supported=ok,method='sam3_full_cap',center_displacement_px=distance,area_ratio=ratio,
                    dimension_ratios=dimensions.tolist(),mask_iou=iou,current=sam3_cap.metadata(c),
                    requires_unchanged_opening=True,
                    limitation='Image-bound text-prompted cap consistency; no new metric pose')
                if ok:return result
                attempts['sam3']=result
            except ActionError as exc:attempts['sam3']=dict(supported=False,reason=str(exc))
        if isinstance(attempts.get('sam2'),dict) and 'method' in attempts['sam2']:
            return dict(attempts['sam2'],sam3_attempt=attempts.get('sam3'))
        return dict(supported=False,reason='No enrolled cap appearance matches initial geometry',attempts=attempts)

    @staticmethod
    def compare(current,base):
        distance=float(np.linalg.norm(np.array(current['center'])-base['center']))
        ratio=current['area']/base['area']
        axes=np.sort(current['ellipse_axes']);base_axes=np.sort(base['ellipse_axes'])
        scale=axes[1]/base_axes[1]
        angle=float(abs(np.degrees(np.arccos(np.clip(axes[0]/axes[1],0,1))-
            np.arccos(np.clip(base_axes[0]/base_axes[1],0,1)))))
        return dict(supported=bool(distance<=12 and .7<=ratio<=1.3 and .8<scale<1.2 and angle<=10),
            center_displacement_px=distance,area_ratio=ratio,current=current,
            diameter_ratio=float(scale),apparent_plane_angle_change_degrees=angle,
            limitation='Current cap top relative to wrist; does not independently measure tube tip or height')
