"""Model-independent geometry/time contracts. No inferred metres or frame retiming.

These utilities do not change any production worker. Adapters must bind their
actual native clock, pixel transform and scene calibration before rendering.
"""
from dataclasses import dataclass
from fractions import Fraction
import numpy as np
from scipy.spatial.transform import Rotation, Slerp

@dataclass(frozen=True)
class FrameClock:
    frames: int
    fps_num: int
    fps_den: int = 1

    def __post_init__(self):
        if type(self.frames) is not int or self.frames<2:raise ValueError('At least two native frames required')
        if type(self.fps_num) is not int or type(self.fps_den) is not int or min(self.fps_num,self.fps_den)<=0:raise ValueError('Positive rational FPS required')

    @property
    def fps(self):return Fraction(self.fps_num,self.fps_den)
    @property
    def duration(self):return Fraction(self.frames,1)/self.fps
    @property
    def last_sample(self):return Fraction(self.frames-1,1)/self.fps
    def times(self,start=0.):return float(start)+np.arange(self.frames)/float(self.fps)
    def receipt(self):
        return dict(frames=self.frames,fps_num=self.fps_num,fps_den=self.fps_den,
            playback_seconds=float(self.duration),first_to_last_seconds=float(self.last_sample),
            note='Playback duration includes last-frame display interval; never use linspace(0, frames/fps, frames).')

def segment_clocks(clocks,*,boundary):
    """Explicit native chunk boundary policy. No hidden dropped/repeated frames.

    own_tail_repeat: all native frames kept, next input repeats previous tail;
    path progress pauses one display interval at each boundary. This is disclosed.
    continuous_samples: no repeated endpoint; needs a backend which can advance
    first-frame time, and cannot be used with an exact own-tail frame-zero guide.
    """
    if boundary not in ('own_tail_repeat','continuous_samples'):raise ValueError('Explicit boundary policy required')
    path_start=Fraction(0);playback_start=Fraction(0);rows=[]
    for i,clock in enumerate(clocks):
        rows.append(dict(index=i,clock=clock.receipt(),path_times=clock.times(path_start),
            playback_times=clock.times(playback_start),repeated_previous_tail=i>0 and boundary=='own_tail_repeat'))
        path_start+=clock.last_sample if boundary=='own_tail_repeat' else clock.duration
        playback_start+=clock.duration
    return rows

def require_paired_clocks(baseline,harness,reference):
    if baseline!=harness or harness!=reference:raise ValueError('Baseline, harness and actual model reference clocks differ')

def sample_poses(source_times,source_c2w,target_times):
    """Sample at physical timestamps, never endpoint-normalise a whole clip."""
    times=np.asarray(source_times,float);target=np.asarray(target_times,float);poses=np.asarray(source_c2w,float)
    if times.ndim!=1 or len(times)<2 or np.any(np.diff(times)<=0) or target.ndim!=1 or not np.isfinite(times).all() or not np.isfinite(target).all():raise ValueError('Invalid timeline')
    validate_poses(poses)
    if len(poses)!=len(times):raise ValueError('Pose/timestamp length mismatch')
    if np.any(np.diff(target)<0) or len(target)==0 or target[0]<times[0]-1e-9 or target[-1]>times[-1]+1e-9:raise ValueError('Trajectory does not cover native reference clock; extend compiler, do not stretch')
    target=np.clip(target,times[0],times[-1]);out=np.repeat(np.eye(4)[None],len(target),axis=0)
    out[:,:3,:3]=Slerp(times,Rotation.from_matrix(poses[:,:3,:3]))(target).as_matrix()
    for k in range(3):out[:,k,3]=np.interp(target,times,poses[:,k,3])
    return out

def validate_poses(poses):
    p=np.asarray(poses,float)
    if p.ndim!=3 or p.shape[1:]!=(4,4) or not np.isfinite(p).all():raise ValueError('Invalid c2w matrices')
    if not np.allclose(p[:,3,:],[0,0,0,1],atol=1e-7):raise ValueError('Invalid homogeneous row')
    rot=p[:,:3,:3]
    if not np.allclose(rot.transpose(0,2,1)@rot,np.eye(3),atol=1e-6) or not np.allclose(np.linalg.det(rot),1,atol=1e-6):raise ValueError('Right-handed rigid cameras required; convert world convention explicitly first')

def validate_similarity(scale,rotation,translation,evidence):
    q=np.asarray(rotation,float);t=np.asarray(translation,float)
    if not evidence or not np.isfinite(scale) or scale<=0 or q.shape!=(3,3) or t.shape!=(3,) or not np.isfinite(t).all():raise ValueError('One evidence-bound positive scene similarity required')
    pose=np.eye(4);pose[:3,:3]=q;validate_poses(pose[None]);return q,t

def transform_world(points,cameras,*,scale,rotation,translation,evidence):
    """Change units/basis of BOTH scene and cameras: image projections invariant.

    This is coordinate conversion, not evidence that the estimated depths or
    physical scale are correct. Moving only the camera is NOT a unit conversion.
    """
    q,t=validate_similarity(scale,rotation,translation,evidence);validate_poses(cameras)
    xyz=np.asarray(points,float)
    if xyz.ndim!=2 or xyz.shape[1]!=3 or not np.isfinite(xyz).all():raise ValueError('Invalid scene vertices')
    out=np.array(cameras,float,copy=True);out[:,:3,:3]=q[None]@out[:,:3,:3]
    out[:,:3,3]=scale*(out[:,:3,3]@q.T)+t
    return scale*(xyz@q.T)+t,out

def transform_intrinsics(intrinsic,pixel_affine):
    """K_native = A_pixels @ K_scene. A must match the ACTUAL RGB/ref warp."""
    k=np.asarray(intrinsic,float);a=np.asarray(pixel_affine,float)
    if k.shape!=(3,3) or a.shape!=(3,3) or not np.isfinite(k).all() or not np.isfinite(a).all():raise ValueError('Invalid camera/pixel matrix')
    if not np.allclose(k[2],[0,0,1]) or not np.allclose(a[2],[0,0,1]) or min(k[0,0],k[1,1])<=0 or abs(np.linalg.det(a))<1e-12:raise ValueError('Invalid projection transform')
    return a@k

def project(points,camera,intrinsic):
    xyz=(np.asarray(points)-camera[:3,3])@camera[:3,:3]
    if np.any(xyz[:,2]<=0):raise ValueError('Test/support point not in front of camera')
    uv=xyz@np.asarray(intrinsic).T
    return uv[:,:2]/uv[:,2:]

def pixel_transform(source_size,target_size,*,policy):
    """Integer resize/crop recipe with pixel-center convention, shared by RGB/K.

    This declares a new adapter transform, not an assertion about undocumented
    backend preprocessing. Pre-sized native inputs avoid a second aspect change.
    Sizes are (width,height); RGB renderer and memory images must share recipe.
    """
    sw,sh=source_size;tw,th=target_size
    if any(type(x) is not int or x<=0 for x in (sw,sh,tw,th)):raise ValueError('Positive integer canvas sizes required')
    if policy=='stretch':rw,rh=tw,th;left=top=0
    elif policy=='center_crop':
        scale=max(tw/sw,th/sh);rw=max(tw,int(np.ceil(sw*scale)));rh=max(th,int(np.ceil(sh*scale)))
        left=(rw-tw)//2;top=(rh-th)//2
    else:raise ValueError('Explicit supported image transform required')
    sx,sy=rw/sw,rh/sh
    affine=np.array([[sx,0,(sx-1)/2-left],[0,sy,(sy-1)/2-top],[0,0,1.]])
    return dict(source_size=[sw,sh],target_size=[tw,th],resize_size=[rw,rh],crop_box=[left,top,left+tw,top+th],pixel_affine=affine.tolist(),policy=policy,pixel_centers=True)

def apply_pixel_transform(image,recipe):
    from PIL import Image
    if list(image.size)!=recipe['source_size']:raise ValueError('RGB source does not match pixel recipe')
    return image.convert('RGB').resize(tuple(recipe['resize_size']),Image.Resampling.BICUBIC).crop(tuple(recipe['crop_box']))

def world_to_model_pixels(original_to_world,original_to_model):
    """Compose original RGB -> world canvas -> native model, retaining exact K.
    The reference is rendered directly with this composed K: do not crop twice.
    """
    a=np.asarray(original_to_world,float);b=np.asarray(original_to_model,float)
    transform_intrinsics(np.eye(3),a);transform_intrinsics(np.eye(3),b)
    return b@np.linalg.inv(a)
