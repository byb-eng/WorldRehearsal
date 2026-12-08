"""Persistent, deliberately coarse articulated proxies in OpenCV world axes.

Root and heading belong to the world; camera changes never move the actor.
Gait phase follows accumulated root travel, so stops hold pose and native clip
boundaries do not restart the walk cycle. This is kinematics, not contact physics.
"""
import ctypes
from pathlib import Path
import subprocess
import numpy as np
from .core import sha


def install_raster(view, cache):
    cache = Path(cache); cache.mkdir(parents=True, exist_ok=True)
    cpp = Path(__file__).resolve().parents[1]/'memobench_mesh_raster.cpp'
    lib = cache/('raster-'+sha(cpp)[:16]+'.so')
    if not lib.exists():
        subprocess.run(['g++','-O3','-std=c++17','-shared','-fPIC',str(cpp),'-o',str(lib)],check=True)
    view.lib = ctypes.CDLL(str(lib)); view.fn = view.lib.raster_depth
    view.fn.argtypes = [ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_int32), ctypes.c_int,
                       ctypes.POINTER(ctypes.c_double), ctypes.c_int, ctypes.c_int,
                       ctypes.c_double, ctypes.POINTER(ctypes.c_float)]
    view.fn.restype = None


def tracks(plan):
    result=[]; ids=set()
    for actor in plan.get('actors', []):
        if actor['id'] in ids or actor['species'] not in ('human','horse','vehicle','bird'):
            raise ValueError('Duplicate actor or unsupported species')
        ids.add(actor['id'])
        keys=actor['root_keyframes']; frames=np.array([k['frame'] for k in keys],float)
        xyz=np.array([k['position'] for k in keys],float)
        yaw=np.array([k['yaw_degrees'] for k in keys],float)
        stride=actor['stride_length']
        if (len(keys)<2 or frames[0]!=0 or frames[-1]!=plan['frames']-1 or
            np.any(np.diff(frames)<=0) or xyz.shape!=(len(keys),3) or
            not np.isfinite(xyz).all() or not np.isfinite(yaw).all() or not np.isfinite(frames).all() or
            not np.isfinite(stride) or stride<=0):
            raise ValueError('Actor root timeline must cover the episode with finite controls')
        t=np.arange(plan['frames'])
        positions=np.stack([np.interp(t,frames,xyz[:,i]) for i in range(3)],axis=1)
        heading=np.interp(t,frames,np.unwrap(np.deg2rad(yaw)))
        distance=np.r_[0,np.cumsum(np.linalg.norm(np.diff(positions,axis=0),axis=1))]
        activity=np.ones(plan['frames'])
        if 'gait_speed_reference' in actor:
            speed=actor['gait_speed_reference']
            if not np.isfinite(speed) or speed<=0:raise ValueError('Invalid gait reference speed')
            steps=np.r_[distance[1]-distance[0],np.diff(distance)]
            for boundary in range(124,len(steps),124):steps[boundary]=steps[boundary-1]
            activity=np.clip(steps/plan['motion']['step_seconds']/speed,0,1)
        result.append(dict(spec=actor,position=positions,yaw=heading,phase=2*np.pi*distance/stride,activity=activity))
    return result


def ellipsoid(center, radii, basis=None):
    rings, sides=7,10
    points=np.array([[np.cos(a)*np.cos(b), np.sin(a), np.cos(a)*np.sin(b)]
                     for a in np.linspace(-np.pi/2,np.pi/2,rings)
                     for b in np.arange(sides)*2*np.pi/sides]) * radii
    if basis is not None: points=points@basis.T
    faces=[]
    for i in range(rings-1):
        for j in range(sides):
            a=i*sides+j; b=i*sides+(j+1)%sides
            faces.extend([[a,a+sides,b],[b,a+sides,b+sides]])
    return points+center,np.array(faces,np.int32)


def layers(track, index):
    parts=[]; phase=track['phase'][index]; spec=track['spec']
    if 'visible_ranges' in spec and not any(lo<=index<hi for lo,hi in spec['visible_ranges']):return []
    def oval(center, radii, gray=155):
        v,f=ellipsoid(np.array(center),np.array(radii));parts.append((v,f,gray))
    def bone(a,b,r=.075,gray=125):
        a,b=np.array(a),np.array(b); delta=b-a; length=np.linalg.norm(delta)
        axis=delta/length; cross=np.cross(axis,[0,0,1.])
        if np.linalg.norm(cross)<.01:cross=np.cross(axis,[1.,0,0])
        cross/=np.linalg.norm(cross); other=np.cross(cross,axis)
        v,f=ellipsoid((a+b)/2,np.array([r,length/2+r*.3,r]),np.column_stack([cross,axis,other]))
        parts.append((v,f,gray))
    def block(center,half,basis=None,gray=155):
        v=np.array([[x,y,z] for x in [-1,1] for y in [-1,1] for z in [-1,1]],float)*half
        if basis is not None:v=v@basis.T
        f=np.array([[0,1,3],[0,3,2],[4,6,7],[4,7,5],
                    [0,4,5],[0,5,1],[2,3,7],[2,7,6],
                    [0,2,6],[0,6,4],[1,5,7],[1,7,3]],np.int32)
        parts.append((v+center,f,gray))
    def rod(a,b,width):
        a,b=np.asarray(a),np.asarray(b);delta=b-a;axis=delta/np.linalg.norm(delta)
        cross=np.cross(axis,[0,0,1.])
        if np.linalg.norm(cross)<.01:cross=np.cross(axis,[1.,0,0])
        cross/=np.linalg.norm(cross)
        block((a+b)/2,np.array([width/2,np.linalg.norm(delta)/2,width/2]),
              np.column_stack([cross,axis,np.cross(cross,axis)]))
    def simple_human(rider=False):
        offset=np.array([0.,-.80,0.]) if rider else np.zeros(3)
        def pt(x,y,z):return np.array([x,y,z])+offset
        # Six primitives: head, trunk, two arms, two legs. No joint bulbs,
        # separate pelvis, hands, feet, facial features or anatomical shading.
        oval(pt(0,-1.72,0),[.14,.16,.14],155)
        block(pt(0,-1.18,0),np.array([.20,.32,.11]))
        for side in [-1,1]:
            angle=.38*np.sin(phase+(0 if side==1 else np.pi))
            hip=pt(side*.11,-.87,0)
            foot=pt(side*.39,-.26,.17) if rider else hip+[0,.85*np.cos(angle),.85*np.sin(angle)]
            rod(hip,foot,.105)
            shoulder=pt(side*.25,-1.45,0)
            hand=pt(side*.22,-1.12,.5) if rider else shoulder+[0,.63*np.cos(angle),-.63*np.sin(angle)]
            rod(shoulder,hand,.085)
    def capsule(a,b,r,depth=None,gray=155):
        a,b=np.asarray(a),np.asarray(b);delta=b-a;length=np.linalg.norm(delta);axis=delta/length
        cross=np.cross(axis,[0,0,1.])
        if np.linalg.norm(cross)<.01:cross=np.cross(axis,[1.,0,0])
        cross/=np.linalg.norm(cross)
        basis=np.column_stack([cross,axis,np.cross(cross,axis)])
        rings=[(t,-length/2) for t in np.linspace(-np.pi/2,0,4)]+[(t,length/2) for t in np.linspace(0,np.pi/2,4)]
        sides=12;vertices=[];faces=[]
        for t,center in rings:
            for phi in np.arange(sides)*2*np.pi/sides:
                vertices.append([r*np.cos(t)*np.cos(phi),center+r*np.sin(t),
                                 (r if depth is None else depth)*np.cos(t)*np.sin(phi)])
        for row in range(len(rings)-1):
            for col in range(sides):
                i=row*sides+col;j=row*sides+(col+1)%sides
                faces.extend([[i,i+sides,j],[j,i+sides,j+sides]])
        parts.append((np.asarray(vertices)@basis.T+(a+b)/2,np.asarray(faces,np.int32),gray))
    def moderate_human(rider=False):
        offset=np.array([0.,-.80,0.]) if rider else np.zeros(3)
        def pt(x,y,z):return np.array([x,y,z])+offset
        # Rounded trunk and constant-width upper/lower limbs, without muscle
        # bulges, separate joint balls, fingers, shoes or facial detail.
        oval(pt(0,-1.72,0),[.14,.16,.14],155)
        capsule(pt(0,-1.58,0),pt(0,-1.47,0),.05)
        capsule(pt(0,-1.31,0),pt(0,-1.05,0),.20,depth=.12)
        for side in [-1,1]:
            s=np.sin(phase+(0 if side==1 else np.pi))
            hip=pt(side*.115,-.88,0)
            knee=pt(side*.34,-.61,.22) if rider else pt(side*.125,-.47,.14*s+.045)
            foot=pt(side*.39,-.26,.17) if rider else pt(side*.125,-.055-.12*max(s,0),.30*s)
            capsule(hip,knee,.065,gray=145);capsule(knee,foot,.055,gray=145)
            shoulder=pt(side*.23,-1.40,0)
            elbow=pt(side*.29,-1.12,.23 if rider else -.15*s+.025)
            hand=pt(side*.22,-1.10,.48) if rider else pt(side*.29,-.86,-.25*s+.045)
            capsule(shoulder,elbow,.05,gray=145);capsule(elbow,hand,.045,gray=145)
    def generic_human(rider=False):
        # Reusable proportions, independent of task ID, garment or source image.
        defaults=dict(head_width=.25,head_height=.28,shoulder_width=.56,
                      waist_width=.44,hip_width=.42,torso_depth=.30,
                      upper_arm_radius=.085,forearm_radius=.070,
                      thigh_radius=.105,calf_radius=.080,stature_scale=1.)
        params=spec.get('body_proportions',{})
        if set(params)-set(defaults):raise ValueError('Unknown body proportion')
        dims=dict(defaults,**params)
        if any(not np.isfinite(v) or v<=0 for v in dims.values()):raise ValueError('Invalid body proportion')
        start=len(parts)
        offset=np.array([0.,-.80,0.]) if rider else np.zeros(3)
        def pt(x,y,z):return np.array([x,y,z])+offset
        oval(pt(0,-1.72,0),[dims['head_width']/2,dims['head_height']/2,.115],165)
        capsule(pt(0,-1.59,0),pt(0,-1.49,0),.065,gray=155)
        # One low-poly torso, slightly tapered: shoulder, waist and hip rings.
        rings=[(-1.55,.13,.10),(-1.43,dims['shoulder_width']/2,dims['torso_depth']/2),
               (-1.05,dims['waist_width']/2,dims['torso_depth']/2),(-.86,dims['hip_width']/2,.14)]
        v=[];faces=[];n=12
        for y,w,d in rings:
            for angle in np.arange(n)*2*np.pi/n:
                # Rounded rectangular cross-section keeps a human trunk outline.
                x=w*np.sign(np.cos(angle))*np.sqrt(abs(np.cos(angle)))
                z=d*np.sign(np.sin(angle))*np.sqrt(abs(np.sin(angle)))
                v.append(pt(x,y,z))
        for row in range(len(rings)-1):
            for j in range(n):
                a=row*n+j;b=row*n+(j+1)%n
                faces.extend([[a,a+n,b],[b,a+n,b+n]])
        for j in range(1,n-1):
            faces.extend([[0,j+1,j],[(len(rings)-1)*n,(len(rings)-1)*n+j,(len(rings)-1)*n+j+1]])
        parts.append((np.array(v),np.array(faces,np.int32),155))
        for side in [-1,1]:
            s=np.sin(phase+(0 if side==1 else np.pi))*track.get('activity',np.ones(index+1))[index]
            hip=pt(side*.13,-.88,0)
            knee=pt(side*.36,-.61,.22) if rider else pt(side*.14,-.48,.14*s+.045)
            ankle=pt(side*.40,-.26,.17) if rider else pt(side*.14,-.09-.12*max(s,0),.30*s)
            capsule(hip,knee,dims['thigh_radius'],gray=145)
            capsule(knee,ankle,dims['calf_radius'],gray=145)
            capsule(ankle+[0,.025,-.025],ankle+[0,.025,.10],.060,gray=145)
            shoulder=pt(side*(dims['shoulder_width']/2+.025),-1.40,0)
            elbow=pt(side*(dims['shoulder_width']/2+.06),-1.12,.23 if rider else -.15*s+.025)
            hand=pt(side*.23,-1.10,.48) if rider else pt(side*(dims['shoulder_width']/2+.05),-.87,-.25*s+.045)
            capsule(shoulder,elbow,dims['upper_arm_radius'],gray=150)
            capsule(elbow,hand,dims['forearm_radius'],gray=150)
        for i in range(start,len(parts)):
            v,f,g=parts[i];parts[i]=((v-offset)*dims['stature_scale']+offset,f,g)
    def human(rider=False):
        # Pelvis underside meets the coarse horse back (y ~= -1.65).
        offset=np.array([0.,-.80,0.]) if rider else np.zeros(3)
        def pt(x,y,z):return np.array([x,y,z])+offset
        oval(pt(0,-1.23,0),[.23,.34,.15],155)
        oval(pt(0,-1.73,.01),[.145,.19,.145],175)
        oval(pt(0,-.91,0),[.19,.13,.14],105)
        for side in [-1,1]:
            s=np.sin(phase+(0 if side==1 else np.pi))
            hip=pt(side*.13,-.91,0)
            if rider:
                knee=pt(side*.36,-.63,.22);foot=pt(side*.40,-.26,.17)
            else:
                knee=pt(side*.14,-.49,.16*s+.05)
                foot=pt(side*.14,-.055-.13*max(s,0),.30*s)
            bone(hip,knee,.095,125);bone(knee,foot,.075,125)
            oval(foot+[0,0,.065],[.09,.06,.16],80)
            shoulder=pt(side*.24,-1.43,0)
            elbow=pt(side*.30,-1.14,.23 if rider else -.16*s)
            hand=pt(side*.22,-1.12,.5) if rider else pt(side*.30,-.88,-.26*s)
            bone(shoulder,elbow,.07,155);bone(elbow,hand,.06,175)
    draw_human={'simple_v2':simple_human,'moderate_v3':moderate_human,'generic_v4':generic_human}.get(spec.get('human_style'),human)
    if spec['species']=='human':draw_human()
    elif spec['species']=='vehicle':
        block(np.array([0.,-.45,0.]),np.array([.75,.25,1.35]),gray=155)
        block(np.array([0.,-.85,-.10]),np.array([.60,.20,.70]),gray=165)
        for x in [-.72,.72]:
            for z in [-.85,.85]:oval([x,-.20,z],[.16,.20,.28],125)
    elif spec['species']=='bird':
        oval([0,-.25,0],[.16,.16,.36],155)
        oval([0,-.32,.36],[.12,.12,.14],165)
        for side in [-1,1]:
            bone([side*.10,-.25,0],[side*.85,-.25-.28*np.sin(phase),-.12],.10,145)
    else:
        oval([0,-1.23,0],[.34,.42,.83],155)
        bone([0,-1.32,.55],[0,-1.97,1.0],.23,155)
        oval([0,-2.04,1.14],[.18,.22,.35],175)
        oval([0,-1.98,1.42],[.145,.14,.20],155)
        for side in [-1,1]:
            bone([side*.12,-2.20,1.02],[side*.15,-2.48,1.04],.06,105)
            for front in [-1,1]:
                s=np.sin(phase+(0 if side*front==1 else np.pi))
                z=front*.56
                hip=[side*.24,-1.12,z]
                knee=[side*.26,-.60,z+.16*s-.06]
                foot=[side*.26,-.07-.16*max(s,0),z+.32*s]
                bone(hip,knee,.10,125);bone(knee,foot,.06,125)
                oval(foot,[.10,.075,.13],80)
        bone([0,-1.35,-.72],[.07*np.sin(phase),-.58,-1.12],.065,80)
        if spec.get('rider',False):draw_human(True)
    yaw=track['yaw'][index];c,s=np.cos(yaw),np.sin(yaw)
    rotation=np.array([[c,0,s],[0,1,0],[-s,0,c]])
    # Merge equal gray values to limit depth buffers while keeping correct occlusion.
    grouped={}
    for v,f,g in parts:
        vs,fs=grouped.setdefault(g,([],[])); offset=sum(len(x) for x in vs)
        vs.append(v@rotation.T+track['position'][index]);fs.append(f+offset)
    return [(np.concatenate(v),np.concatenate(f),g) for g,(v,f) in grouped.items()]
